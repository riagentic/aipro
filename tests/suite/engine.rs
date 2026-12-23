//! The broker with an engine behind it, on the wall clock as the app runs it: a stand-in engine
//! (registered as the music runtime) that holds one model at a time, loads in 100 ms, refuses a
//! load while the model it holds is in use ("busy: …", as aipro's referee says it), streams its
//! words and runs as long as a request's `params.ms` says. aio's tests/sim.test.ts asks the rules
//! never to lose to plain FIFO; the pure rules are simulated in crates/sched/tests/sim.rs, these
//! run them through the cell, its queue and its parallel calls.
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use aio::Handle;
use aio::serde_json::{Value, json};
use aipro::broker::{Broker, BrokerCalls};
use aipro::pool::{Pool, PoolCalls, Snapshot};
use aipro_contract::{Cap, Chunk, Output, Reply, Response, Status};
use aipro_engines::BoxFut;
use aipro_engines::engines::Engine;
use aipro_engines::run::{Progress, RunCtx};
use aipro_pick::defaults::{MUSE_GLIMMER, MUSE_GLIMMER_GGUF};
use aipro_pick::models::{Model, RuntimeId};
use aipro_runners::hw::{Gpu, Hw};
use aipro_sched::engine::EngineInfo;

const LOAD: Duration = Duration::from_millis(100);

#[derive(Default)]
struct Fake {
    loaded: Option<String>,
    loads: u32,
    running: usize,
    most: usize,
}

static FAKE: Mutex<Fake> = Mutex::new(Fake { loaded: None, loads: 0, running: 0, most: 0 });

fn fake() -> MutexGuard<'static, Fake> {
    FAKE.lock().unwrap_or_else(|e| e.into_inner())
}

struct Stand;

impl Engine for Stand {
    fn id(&self) -> &'static str {
        "music"
    }
    fn info(&self) -> BoxFut<'_, Result<(EngineInfo, Vec<Model>), String>> {
        Box::pin(async { Err("a test's stand-in".into()) })
    }
    fn run(&self, ctx: RunCtx) -> BoxFut<'_, Result<Output, String>> {
        Box::pin(run(ctx))
    }
    fn start(&self) -> BoxFut<'_, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }
    fn stop(&self) -> BoxFut<'_, ()> {
        Box::pin(async {})
    }
}

/// Counts a run while it lives (a cancel drops it mid-sleep).
struct Running;

impl Drop for Running {
    fn drop(&mut self) {
        fake().running -= 1;
    }
}

async fn run(ctx: RunCtx) -> Result<Output, String> {
    let id = ctx.model.id.clone();
    if id == MUSE_GLIMMER {
        return Err("busy: needs 22.9 GB of GPU memory".into());
    }
    let load = {
        let mut f = fake();
        match &f.loaded {
            Some(m) if *m == id => false,
            Some(m) if ctx.in_use.contains(m) => return Err(format!("busy: {m} is in use")),
            _ => {
                (f.loaded, f.loads) = (Some(id.clone()), f.loads + 1);
                true
            }
        }
    };
    if load {
        (ctx.progress)(Progress::new("load", None, None));
        tokio::time::sleep(LOAD).await;
        shown_loaded(&id);
    }
    let _on = {
        let mut f = fake();
        f.running += 1;
        f.most = f.most.max(f.running);
        Running
    };
    (ctx.progress)(Progress::new("generate", None, None));
    let text = ctx.input.text.clone().unwrap_or_default();
    let value = match ctx.task {
        Cap::Transcribe => json!({
            "text": "dobrý den. jak se máte",
            "lang": "cs",
            "segments": [
                { "start": 0, "end": 1, "text": "dobrý den.", "words": [] },
                { "start": 1, "end": 2, "text": " ", "words": [] },
                { "start": 2, "end": 3, "text": "jak se máte", "words": [] },
            ],
            "toEnglish": true,
        }),
        Cap::Translate => json!(format!("EN {}", text.trim())),
        _ => {
            // `params.gap`: ms between words; `params.rate`: a progress step with each word, as an
            // engine saying its token rate does.
            let gap = ctx.params.get("gap").and_then(Value::as_u64).unwrap_or(10);
            let rate = ctx.params.get("rate").is_some_and(|v| v == true);
            let words: Vec<&str> = text.split_whitespace().collect();
            for (i, w) in words.iter().enumerate() {
                (ctx.chunk)(Chunk::Delta { text: format!("{w} ") });
                if rate {
                    let mut p = Progress::new("generate", Some((i + 1) as f64 / words.len() as f64), None);
                    p.p.rate = Some(i as f64);
                    (ctx.progress)(p);
                }
                tokio::time::sleep(Duration::from_millis(gap)).await;
            }
            json!(text.to_uppercase())
        }
    };
    let ms = ctx.params.get("ms").and_then(Value::as_u64).unwrap_or(50);
    tokio::time::sleep(Duration::from_millis(ms)).await;
    Ok(Output::Value { value })
}

/// The pool's next probe: `id` in memory, the stand-in's others not.
fn shown_loaded(id: &str) {
    let p = aipro::links::pool().expect("wired");
    let s = p.state();
    let models = s.models.iter().cloned().map(|mut m| {
        if m.runtime == RuntimeId::Music {
            m.loaded = m.id == id;
        }
        m
    });
    let snap = Snapshot {
        hw: s.hw.clone(),
        runtimes: s.runtimes.clone(),
        models: models.collect(),
        at: s.at + 1,
        engines: None,
    };
    p.apply(snap).expect("the probe applies");
}

fn model(name: &str, tasks: &[Cap], loaded: bool) -> Model {
    let mut m = Model::new(name, RuntimeId::Music, true);
    (m.id, m.tasks, m.size_b, m.loaded) = (format!("music/{name}"), tasks.to_vec(), 100_000, loaded);
    m
}

static STAND: Stand = Stand;

/// One 24 GB GPU, 64 GB of RAM.
fn hw() -> Hw {
    let gb = 1_000_000_000;
    let gpu = Gpu {
        id: "nvidia:0".into(),
        name: "GPU".into(),
        total_b: 24 * gb,
        used_b: 2 * gb,
        util: 0.0,
        display: false,
        procs: None,
    };
    Hw { gpus: vec![gpu], ram_total_b: 64 * gb, ram_used_b: 16 * gb, cpu: "cpu".into(), cores: 16, cpu_load: 5.0 }
}

struct World {
    broker: Handle<Broker>,
    _x: MutexGuard<'static, ()>,
}

impl Drop for World {
    fn drop(&mut self) {
        _ = std::fs::remove_dir_all(aipro_io::paths::home());
    }
}

/// The cells wired as the app wires them, with these models; the stand-in holding `loaded`.
fn world(models: Vec<Model>) -> World {
    let x = aio::testing::exclusive();
    crate::sandbox();
    aipro::world::register(&STAND);
    *fake() = Fake { loaded: models.iter().find(|m| m.loaded).map(|m| m.id.clone()), ..Fake::default() };
    let (pool, broker) = (Handle::<Pool>::memory(), Handle::<Broker>::memory());
    aipro::links::wire(&pool, &broker);
    pool.apply(Snapshot { hw: hw(), runtimes: vec![], models, at: 1, engines: None }).unwrap();
    World { broker, _x: x }
}

fn ask(w: &World, app: &str, model: &str, req: Value) -> aio::Answer<Response> {
    w.broker.ask(app.into(), json!({ "model": model }), req, None).expect("asked")
}

fn out(r: Response) -> Value {
    match r {
        Reply::Ok(d) => match d.output {
            Output::Value { value } => value,
            Output::Files { .. } => panic!("files"),
        },
        Reply::Declined(d) => panic!("declined: {}", d.reason),
    }
}

async fn until(what: &str, f: impl Fn() -> bool) {
    let end = Instant::now() + Duration::from_secs(5);
    while !f() {
        assert!(Instant::now() < end, "never: {what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn a_model_with_no_room_gives_way_to_its_stand_in() {
    let as_id = |id: &str| Model { id: id.into(), ..model("muse", &[Cap::Text], false) };
    let w = world(vec![as_id(MUSE_GLIMMER), as_id(MUSE_GLIMMER_GGUF)]);
    let req = json!({ "v": 1, "id": "f1", "input": { "text": "hi" } });
    let r = ask(&w, "app-a", MUSE_GLIMMER, req).await.unwrap();
    let Reply::Ok(done) = &r else { panic!("declined") };
    assert_eq!(done.served.model, MUSE_GLIMMER_GGUF);
    assert!(done.served.note.contains("has no room"), "{}", done.served.note);
    assert_eq!(out(r), json!("HI"));
}

#[tokio::test]
async fn two_asks_run_side_by_side() {
    let w = world(vec![model("a", &[Cap::Text], true)]);
    let started = Instant::now();
    let req = |id: &str| json!({ "v": 1, "id": id, "input": { "text": "hi" }, "params": { "ms": 300 } });
    let (x, y) = tokio::join!(ask(&w, "app-a", "music/a", req("p1")), ask(&w, "app-b", "music/a", req("p2")));
    assert_eq!((out(x.unwrap()), out(y.unwrap())), (json!("HI"), json!("HI")));
    assert_eq!(fake().most, 2, "both on the engine at once");
    assert!(started.elapsed() < Duration::from_millis(550), "side by side: {:?}", started.elapsed());
}

#[tokio::test]
async fn an_ask_streams_its_words_and_answers_what_served_it() {
    let w = world(vec![model("a", &[Cap::Text], false)]);
    let mut pieces = aipro::runs::subscribe("s1");
    let r =
        ask(&w, "app-a", "music/a", json!({ "v": 1, "id": "s1", "input": { "text": "one two three" } })).await.unwrap();
    let Reply::Ok(done) = &r else { panic!("declined") };
    assert_eq!((done.id.as_str(), done.served.model.as_str()), ("s1", "music/a"));
    assert_eq!(out(r), json!("ONE TWO THREE"));
    let mut words = String::new();
    let mut phases = vec![];
    while let Ok(c) = pieces.try_recv() {
        match c {
            Chunk::Delta { text } => words.push_str(&text),
            Chunk::Progress(p) => phases.extend(p.phase),
            other => panic!("a music run streams no {other:?}"),
        }
    }
    assert_eq!(words, "one two three ");
    assert_eq!(phases, ["load", "generate"], "its load, then its run");
    let st = w.broker.state();
    let row = st.reqs.iter().find(|r| r.id == "s1").unwrap();
    assert_eq!((row.status, row.pct), (Status::Done, 1.0));
    assert!(st.load_ms.contains_key("music/a"), "its load timed");
    assert!(st.leases.is_empty(), "the one-shot lease is gone");
}

#[tokio::test]
async fn cancel_stops_a_running_request_at_once() {
    let w = world(vec![model("a", &[Cap::Text], true)]);
    let started = Instant::now();
    let r = ask(
        &w,
        "app-a",
        "music/a",
        json!({ "v": 1, "id": "c1", "input": { "text": "x" }, "params": { "ms": 10_000 } }),
    );
    until("it runs", || fake().running == 1).await;
    assert!(w.broker.cancel("c1".into()).unwrap());
    let r = r.await.unwrap();
    let Reply::Declined(d) = r else { panic!("served") };
    assert_eq!(d.reason, "cancelled");
    assert!(started.elapsed() < Duration::from_secs(2));
    assert_eq!(w.broker.state().reqs[0].status, Status::Cancelled);
    assert_eq!(fake().running, 0, "the engine stopped computing");
}

/// A caller that hung up while its model was still being looked up (an `hf:` fetch takes a while):
/// no request had begun, so nothing could be stopped then. Without remembering that cancel, the
/// ask went on to load the model and answer nobody.
#[tokio::test]
async fn a_hang_up_before_begin_refuses_the_request() {
    let w = world(vec![model("a", &[Cap::Text], false)]);
    assert!(!w.broker.cancel("h1".into()).unwrap(), "no request of that id had begun");
    let req = |id: &str| json!({ "v": 1, "id": id, "input": { "text": "hi" } });
    let Reply::Declined(d) = ask(&w, "app-a", "music/a", req("h1")).await.unwrap() else {
        panic!("a request nobody listens to was served");
    };
    assert_eq!(d.reason, "cancelled");
    let (loads, running) = {
        let f = fake();
        (f.loads, f.running)
    };
    assert_eq!((loads, running), (0, 0), "the engine ran for nobody");
    // the id is free again: the cancel was for the request that never began
    assert_eq!(out(ask(&w, "app-a", "music/a", req("h1")).await.unwrap()), json!("HI"));
}

#[tokio::test]
async fn alternating_models_load_less_than_fifo_and_every_ask_is_answered() {
    // Two apps, two models, one fits at a time: asked A B A B. FIFO loads four times; aipro serves
    // the second A while A is in, and B once A's grace (its load + 2 s) is over: two loads.
    let w = world(vec![model("a", &[Cap::Text], false), model("b", &[Cap::Text], false)]);
    let req = |id: &str| json!({ "v": 1, "id": id, "input": { "text": "x" }, "params": { "ms": 100 } });
    let asks = [
        ("app-1", "music/a", "r1"),
        ("app-2", "music/b", "r2"),
        ("app-1", "music/a", "r3"),
        ("app-2", "music/b", "r4"),
    ];
    let answers: Vec<_> = asks.iter().map(|(app, m, id)| ask(&w, app, m, req(id))).collect();
    let mut ok = 0;
    for a in answers {
        out(a.await.unwrap());
        ok += 1;
    }
    assert_eq!((ok, fake().loads), (4, 2), "all answered, two loads (FIFO: four)");
    let st = w.broker.state();
    let ran = |id: &str| st.reqs.iter().find(|r| r.id == id).and_then(|r| r.ran).unwrap();
    assert!(ran("r3") < ran("r2"), "the second A ran while A was in");
}

#[tokio::test]
async fn a_transcript_its_model_could_not_translate_comes_back_in_english() {
    let w = world(vec![model("ear", &[Cap::Transcribe], true), model("tr", &[Cap::Translate], false)]);
    let req = json!({ "v": 1, "id": "t1", "input": { "audio": "a.wav" } });
    let r = w.broker.ask("app-a".into(), json!({ "task": "speech.transcribe" }), req, None).unwrap().await.unwrap();
    let v = out(r);
    // As aio joins them: the blank segment, kept, between the two.
    assert_eq!(v["text"], json!("EN dobrý den.   EN jak se máte"), "{v}");
    let segs: Vec<&str> = v["segments"].as_array().unwrap().iter().map(|s| s["text"].as_str().unwrap()).collect();
    assert_eq!(segs, ["EN dobrý den.", " ", "EN jak se máte"], "blank segments kept as they were");
    assert!(w.broker.state().leases.is_empty(), "the translation's lease is gone too");
}

#[tokio::test]
async fn the_event_log_keeps_no_prompt_and_no_answer() {
    let w = world(vec![model("a", &[Cap::Text], true)]);
    let b = &w.broker;
    let say = json!({ "v": 1, "id": "p1", "input": { "text": "violet kestrel quartz" } });
    out(ask(&w, "app-a", "music/a", say).await.unwrap());
    let g = b.connect("app-a".into(), json!({ "model": "music/a" }), None).unwrap().await.unwrap();
    let Reply::Ok(g) = g else { panic!("declined") };
    let run = json!({ "v": 1, "id": "p2", "input": { "text": "amber heron" } });
    out(b.run(g.lease.id.clone(), run).unwrap().await.unwrap());
    _ = b.tokens("media/x".into(), "cobalt lynx".into()).unwrap().await;
    let events = b.store(|s| s.events()).unwrap();
    let methods: Vec<&str> = events.iter().map(|e| e.method.as_str()).collect();
    assert!(methods.iter().any(|m| m.starts_with("ask.")), "the ask's steps are logged: {methods:?}");
    let text = aio::serde_json::to_string(&events.iter().map(|e| (&e.args, &e.inputs)).collect::<Vec<_>>()).unwrap();
    for secret in ["violet", "VIOLET", "kestrel", "amber", "HERON", "cobalt"] {
        assert!(!text.contains(secret), "{secret} is in the event log");
    }
    let content = |m: &str| m.starts_with("ask") || m.starts_with("run") || m.starts_with("tokens");
    for e in events.iter().filter(|e| content(&e.method)) {
        assert!(e.args.get("$redacted").is_some(), "{}: {}", e.method, e.args);
    }
}

/// The broker's events for one streamed ask of `n` words over about `ms` (each word a progress
/// step when `rate`), its Requests list full (`full`: 100 kept) or not: how many, their stored
/// bytes (method, arguments, inputs), and how long it really ran (a loaded machine stretches it).
async fn logged(n: usize, ms: u64, rate: bool, full: bool) -> (usize, usize, Duration) {
    let w = world(vec![model("a", &[Cap::Text], true)]);
    for _ in 0..if full { 100 } else { 0 } {
        let no = w.broker.connect("app-a".into(), json!({ "task": "video" }), None).unwrap().await.unwrap();
        assert!(matches!(no, Reply::Declined(_)));
    }
    let text = vec!["word"; n].join(" ");
    let req = json!({ "v": 1, "id": "n", "input": { "text": text }, "params": { "gap": ms / n as u64, "rate": rate, "ms": 0 } });
    let t = Instant::now();
    out(ask(&w, "app-a", "music/a", req).await.unwrap());
    let took = t.elapsed();
    let events = w.broker.store(|s| s.events()).unwrap();
    let mine: Vec<_> = events.iter().filter(|e| e.method.starts_with("ask")).collect();
    let bytes = mine
        .iter()
        .map(|e| e.method.len() + e.args.to_string().len() + aio::serde_json::to_string(&e.inputs).unwrap().len())
        .sum();
    (mine.len(), bytes, took)
}

#[tokio::test]
async fn a_streamed_ask_commits_its_row_at_most_every_2_s() {
    for (n, ms, rate, full) in
        [(200, 1_000, false, false), (200, 1_000, true, false), (600, 5_000, true, false), (600, 5_000, true, true)]
    {
        let (events, bytes, took) = logged(n, ms, rate, full).await;
        eprintln!(
            "ask of {n} words over {ms} ms, ran {took:?} (progress each word: {rate}, 100 requests kept: {full}): {events} events, {bytes} bytes"
        );
        // Its call; its run's start; each 2 s of progress that changed; its end.
        assert!(events <= 3 + (took.as_millis() / 2_000) as usize + 1, "{events} events in {took:?}");
    }
}

/// A request held behind another model is told why while it waits: the queue piece goes to a
/// listener that subscribed before it asked — the OpenAI address asks with no parts sink of its
/// own, so `runs::tell` is its only stream — and the run's own pieces follow it.
#[tokio::test]
async fn a_waiting_ask_tells_its_listener_why_it_waits() {
    let w = world(vec![model("a", &[Cap::Text], true), model("b", &[Cap::Text], false)]);
    let waiting = async {
        let mut pieces = aipro::runs::subscribe("q1");
        let r = ask(&w, "app-b", "music/b", json!({ "v": 1, "id": "q1", "input": { "text": "hi" } })).await;
        let mut seen: Vec<(String, String)> = vec![];
        while let Ok(c) = pieces.try_recv() {
            if let Chunk::Progress(p) = c {
                seen.push((p.phase.unwrap_or_default(), p.note.unwrap_or_default()));
            }
        }
        (r, seen)
    };
    let busy = json!({ "v": 1, "id": "a1", "input": { "text": "hi" }, "params": { "ms": 400 } });
    let (_, (r, seen)) = tokio::join!(ask(&w, "app-a", "music/a", busy), waiting);
    assert_eq!(out(r.unwrap()), json!("HI"), "it ran once the other model let go");
    let phases: Vec<&str> = seen.iter().map(|(p, _)| p.as_str()).collect();
    assert!(phases.len() >= 3 && phases[0] == "queue", "why it waits comes first: {phases:?}");
    assert!(phases[..phases.len() - 2].iter().all(|p| *p == "queue"), "only queue while it waits: {phases:?}");
    assert_eq!(&phases[phases.len() - 2..], ["load", "generate"], "then its load and its run: {phases:?}");
    assert!(seen.iter().any(|(p, n)| p == "queue" && n == "music/a is in use"), "{seen:?}");
}

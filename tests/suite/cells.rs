//! The cells (aio's tests/cells.test.ts, the broker's part of tests/remote.test.ts): the pool's
//! choices, the broker's leases, requests, queue and pipelines, and who may call what. Each test
//! owns the process (`exclusive`): the cells meet through process-wide links, and aipro's home is
//! the test's own.
use std::sync::Arc;
use std::time::Duration;

use aio::Handle;
use aio::serde_json::{Value, json};
use aio::testing::TestCells;
use aio::{Answer, By, Caller};
use aipro::broker::{Broker, BrokerCalls, broker_for};
use aipro::pool::{Pool, PoolCalls, Snapshot, twins_once};
use aipro_contract::{
    Cap, DeclineKind, Grant, LEASE_TTL_MS, Lease, Reply, Req, Response, Session, SessionGrant, Status,
};
use aipro_io::probe::Runtime;
use aipro_pick::defaults::recommended;
use aipro_pick::models::{Model, RuntimeId, tasks_of, vram_need};
use aipro_pick::pipeline::pinned_of;
use aipro_runners::hw::{Gpu, Hw};
use serde::de::DeserializeOwned;

const GB: u64 = 1_000_000_000;

/// tests/_fixtures.ts: a model of Ollama's, its tasks from its name.
fn model(name: &str, size_gb: f64) -> Model {
    let mut m = Model::new(name, RuntimeId::Ollama, true);
    m.tasks = tasks_of(name, &[]);
    m.size_b = (size_gb * GB as f64) as u64;
    m
}

fn hw() -> Hw {
    let gpu = Gpu {
        id: "nvidia:0".into(),
        name: "GPU".into(),
        total_b: 24 * GB,
        used_b: 2 * GB,
        util: 0.0,
        display: true,
        procs: None,
    };
    Hw { gpus: vec![gpu], ram_total_b: 64 * GB, ram_used_b: 16 * GB, cpu: "cpu".into(), cores: 16, cpu_load: 5.0 }
}

fn models() -> Vec<Model> {
    let mut cloud = model("giant:cloud", 0.0);
    cloud.paid = true;
    vec![
        model("small:2b", 2.0),
        model("mid:8b", 6.0),
        model("big:30b", 20.0),
        model("nomic-embed-text", 0.3),
        model("llava:7b", 7.0),
        cloud,
    ]
}

/// Ollama "up", nothing listening behind it.
fn runtimes() -> Vec<Runtime> {
    vec![Runtime {
        id: "ollama".into(),
        name: "Ollama".into(),
        endpoint: "http://127.0.0.1:1".into(),
        up: true,
        error: None,
    }]
}

fn snap(models: Vec<Model>) -> Snapshot {
    Snapshot { hw: hw(), runtimes: runtimes(), models, at: 1, engines: None }
}

/// A machine that can do the whole voice loop: whisper on the GPU, a chat model, a voice on the CPU.
fn voice_models() -> Vec<Model> {
    let mut whisper = model("ggml-large-v3-turbo", 1.5);
    (whisper.id, whisper.runtime, whisper.tasks, whisper.need_b) =
        ("whisper/ggml-large-v3-turbo".into(), RuntimeId::Whisper, vec![Cap::Transcribe], Some(3 * GB));
    let mut kokoro = model("kokoro", 0.3);
    (kokoro.id, kokoro.runtime, kokoro.tasks, kokoro.need_b, kokoro.langs) =
        ("speech/kokoro".into(), RuntimeId::Speech, vec![Cap::Speech], Some(0), Some(vec!["en".into(), "cs".into()]));
    [models(), vec![whisper, kokoro]].concat()
}

/// The cells, wired as the app wires them, on virtual time: the pool a plain in-memory cell
/// (its probe never runs: a test's models are what it says), the broker a test cell.
struct World {
    t: TestCells,
    pool: Handle<Pool>,
    broker: Handle<Broker>,
    _x: std::sync::MutexGuard<'static, ()>,
}

impl Drop for World {
    fn drop(&mut self) {
        _ = std::fs::remove_dir_all(aipro_io::paths::home());
    }
}

fn world() -> World {
    let x = aio::testing::exclusive();
    crate::sandbox();
    let mut t = TestCells::new();
    let (pool, broker) = (Handle::<Pool>::memory(), t.cell::<Broker>());
    aipro::links::wire(&pool, &broker);
    World { t, pool, broker, _x: x }
}

/// `world` with the fixtures' machine scanned.
fn seeded() -> World {
    let w = world();
    w.pool.apply(snap(models())).unwrap();
    w
}

/// An async method's end: at once when it ended in its first part, else once the effects settle.
#[track_caller]
fn end<R: DeserializeOwned>(t: &mut TestCells, a: aio::Result<Answer<R>>) -> aio::Result<R> {
    let mut a = a?;
    if let Some(r) = a.now() {
        return r;
    }
    t.settle();
    a.now().expect("answered once settled")
}

/// A task as the wire says it.
fn name(t: aipro_contract::Task) -> String {
    aio::serde_json::to_value(t).unwrap().as_str().unwrap().into()
}

fn need(task: &str) -> Value {
    json!({ "task": task })
}

fn text(id: &str) -> Value {
    json!({ "v": 1, "id": id, "input": { "text": "x" } })
}

fn interactive() -> Option<Value> {
    Some(json!("interactive"))
}

fn lease(g: Grant) -> Lease {
    match g {
        Reply::Ok(g) => g.lease,
        Reply::Declined(d) => panic!("declined: {}", d.reason),
    }
}

fn session(g: SessionGrant) -> Session {
    match g {
        Reply::Ok(g) => g.session,
        Reply::Declined(d) => panic!("declined: {}", d.reason),
    }
}

/// A refusal's kind and reason; None: it was served.
fn no<T>(r: &Reply<T>) -> Option<(DeclineKind, &str)> {
    match r {
        Reply::Ok(_) => None,
        Reply::Declined(d) => Some((d.kind, d.reason.as_str())),
    }
}

fn status(b: &Handle<Broker>, id: &str) -> Option<Status> {
    b.state().reqs.iter().find(|r| r.id == id).map(|r| r.status)
}

#[test]
fn prefer_pins_a_capable_model_refuses_one_that_cant_auto_clears() {
    let mut w = world();
    let p = w.t.cell::<Pool>();
    p.apply(snap(models())).unwrap();
    let tr = || aipro_contract::TaskId::TextTranslate;
    p.prefer(tr(), Some("ollama/big:30b".into())).unwrap();
    assert_eq!(p.state().preferred.get(&tr()).map(String::as_str), Some("ollama/big:30b"));
    let e = p.prefer(tr(), Some("ollama/nomic-embed-text".into())).unwrap_err();
    assert!(e.why.contains("cannot do"), "{e}");
    p.prefer(tr(), None).unwrap();
    assert!(!p.state().preferred.contains_key(&tr()));
    // Choosing the recommended model is no choice: it follows the reviews.
    p.prefer(tr(), Some("ollama/big:30b".into())).unwrap();
    p.prefer(tr(), recommended(tr()).map(String::from)).unwrap();
    assert!(!p.state().preferred.contains_key(&tr()));
}

#[test]
fn set_loaded_refuses_unknown_models_and_runtimes_it_cant_drive() {
    let mut w = world();
    let p = w.t.cell::<Pool>();
    let mut x = models()[0].clone();
    (x.id, x.runtime) = ("lmstudio/x".into(), RuntimeId::Lmstudio);
    p.apply(snap(vec![x])).unwrap();
    let e = end(&mut w.t, p.set_loaded("nope".into(), true)).unwrap_err();
    assert!(e.why.contains("unknown model"), "{e}");
    let e = end(&mut w.t, p.set_loaded("lmstudio/x".into(), true)).unwrap_err();
    assert!(e.why.contains("Ollama and own engines"), "{e}");
}

#[test]
fn connect_refuses_a_bad_need_before_it_reaches_pick() {
    let mut w = world();
    let e = end(&mut w.t, w.broker.connect("app".into(), json!({}), interactive())).unwrap_err();
    assert!(e.why.contains("give a task, a model"), "{e}");
    let e = end(&mut w.t, w.broker.connect("bad app!".into(), need("text"), interactive())).unwrap_err();
    assert!(e.why.contains("app id"), "{e}");
}

#[test]
fn a_lease_reports_what_serves_it_and_refusals_are_requests_too() {
    let mut w = seeded();
    let b = w.broker.clone();
    let caps = b.capabilities().unwrap();
    let now = |t: &str| caps.iter().find(|c| name(c.task) == t).map(|c| c.now);
    assert_eq!((now("text.translate"), now("image.generate")), (Some(true), Some(false)));

    let l = lease(end(&mut w.t, b.connect("app-a".into(), need("translate"), interactive())).unwrap());
    let s = &l.served;
    assert_eq!((s.model.as_str(), s.engine.as_str(), s.why), ("ollama/mid:8b", "ollama", aipro_contract::Why::Quality));
    assert!(b.beat(l.id.clone()).unwrap());

    let g = end(&mut w.t, b.connect("app-a".into(), need("video"), Some(json!("background")))).unwrap();
    assert_eq!(no(&g).map(|x| x.0), Some(DeclineKind::Unsupported));
    let st = b.state();
    let reqs: Vec<_> = st.reqs.iter().map(|r| (r.status, r.task.map(name))).collect();
    assert_eq!(reqs, [(Status::Refused, Some("video".to_string()))]);
    assert_eq!(st.apps["app-a"].refused, 1);

    b.release(l.id.clone()).unwrap();
    assert!(!b.beat(l.id).unwrap());
}

#[test]
fn run_fails_loud_expired_lease_bad_envelope_dead_runtime() {
    let mut w = seeded();
    let b = w.broker.clone();
    let r = end(&mut w.t, b.run("nope".into(), json!({ "v": 1, "input": { "text": "x" } }))).unwrap();
    assert_eq!(no(&r).map(|x| x.1), Some("lease expired — connect again"));
    let l = lease(end(&mut w.t, b.connect("app-a".into(), need("text"), interactive())).unwrap());
    let bad = end(&mut w.t, b.run(l.id.clone(), json!({ "v": 2, "input": { "text": "x" } }))).unwrap();
    assert_eq!(no(&bad).map(|x| x.1), Some("envelope v2 ≠ v1"));
    // Ollama "up" but nothing listens on :1: the call itself fails, recorded.
    let down = end(&mut w.t, b.run(l.id, text("r1"))).unwrap();
    assert!(no(&down).is_some());
    assert_eq!(status(&b, "r1"), Some(Status::Failed));
    assert_eq!(b.state().apps["app-a"].failed, 1);
}

#[test]
fn sweep_expires_leases_that_stopped_beating() {
    let mut w = seeded();
    let b = w.broker.clone();
    lease(end(&mut w.t, b.connect("app-b".into(), need("text"), interactive())).unwrap());
    b.sweep().unwrap();
    assert_eq!(b.state().leases.len(), 1);
    w.t.advance(Duration::from_millis(LEASE_TTL_MS + 1));
    b.sweep().unwrap();
    assert_eq!(b.state().leases.len(), 0);
}

#[test]
fn ask_is_connect_run_release_in_one_call() {
    let mut w = seeded();
    let b = w.broker.clone();
    let r = end(&mut w.t, b.ask("app-a".into(), need("video"), json!({ "v": 1, "input": {} }), None)).unwrap();
    assert_eq!(no(&r).map(|x| x.0), Some(DeclineKind::Unsupported));
    // Nothing listens behind the fixture runtime: a recorded failure, and the one-shot lease
    // is gone either way.
    let r = end(&mut w.t, b.ask("app-a".into(), need("text"), text("q1"), None)).unwrap();
    assert!(no(&r).is_some());
    assert_eq!(status(&b, "q1"), Some(Status::Failed));
    assert!(b.state().leases.is_empty());
}

#[test]
fn a_bad_priority_is_refused_never_stored() {
    let mut w = seeded();
    let b = w.broker.clone();
    let r = end(&mut w.t, b.ask("app-a".into(), need("text"), text("q2"), Some(json!({ "seconds": 2 })))).unwrap();
    assert_eq!(no(&r).map(|x| x.1), Some(r#"priority: "interactive" or "background""#));
    assert_eq!(status(&b, "q2"), None);
}

#[test]
fn drop_app_ends_a_gone_apps_leases_only() {
    let mut w = seeded();
    let b = w.broker.clone();
    for app in ["app-a", "app-b"] {
        lease(end(&mut w.t, b.connect(app.into(), need("text"), interactive())).unwrap());
    }
    b.dropApp("app-a".into()).unwrap();
    assert_eq!(b.state().leases.iter().map(|l| l.app.as_str()).collect::<Vec<_>>(), ["app-b"]);
}

/// A gone app's queued requests leave; another app's, and one an OpenAI caller of that name still
/// waits for, stay.
#[test]
fn drop_queued_cancels_a_gone_apps_waiting_requests_only() {
    let mut w = seeded();
    let b = w.broker.clone();
    for app in ["app-a", "app-b"] {
        lease(end(&mut w.t, b.connect(app.into(), need("text"), interactive())).unwrap());
        b.pause_app(app.into(), true).unwrap();
    }
    let _heard = aipro::runs::subscribe("dq-http");
    let asks = [("app-a", "dq-a"), ("app-a", "dq-http"), ("app-b", "dq-b")];
    let mut asks = asks.map(|(app, id)| {
        let req = json!({ "v": 1, "id": id, "input": { "text": "x" }, "wait": 300 });
        b.ask(app.into(), need("text"), req, None).unwrap()
    });
    b.dropQueued("app-a".into()).unwrap();
    w.t.advance(Duration::from_millis(300));
    let why = asks.each_mut().map(|a| no(&a.now().expect("answered").unwrap()).map(|x| x.1.to_string()));
    let paused = Some("paused in aipro".to_string()); // waited its 300 ms out
    assert_eq!(why, [Some("cancelled".into()), paused.clone(), paused]);
}

#[test]
fn open_holds_a_whole_voice_pipeline_pinned() {
    let w = world();
    w.pool.apply(snap(voice_models())).unwrap();
    let b = w.broker.clone();
    let s = session(b.open("app-v".into(), json!({ "preset": "voice", "lang": "en" }), None).unwrap());
    let tasks: Vec<String> = s.leases.iter().map(|l| name(l.task)).collect();
    assert_eq!(tasks, ["speech.transcribe", "text.chat", "speech.say"]);
    let st = b.state();
    assert_eq!((st.leases.len(), st.sessions.len()), (3, 1));
    // Every stage is pinned: the referee may never free one of these.
    assert_eq!(pinned_of(&st.sessions, None), s.leases.iter().map(|l| l.model.clone()).collect::<Vec<_>>());
    // The CPU voice holds no GPU memory; the ear and the mouth do.
    let ms = voice_models();
    let need = |id: &str| vram_need(ms.iter().find(|m| m.id == id).unwrap());
    assert_eq!(need("speech/kokoro"), 0.0);
    assert_eq!(s.need_b as f64, s.leases.iter().map(|l| need(&l.model)).sum::<f64>().round());
    assert!(s.need_b >= 3 * GB);
}

#[test]
fn a_pipeline_is_all_or_nothing_up_front() {
    let w = world();
    // The ear and the mouth each want more than one GPU: both would need the hybrid slot, and
    // aipro holds one hybrid model at a time. Refused before a single model is held.
    let big = voice_models()
        .into_iter()
        .map(|mut m| {
            if m.id == "whisper/ggml-large-v3-turbo" || m.id == "ollama/big:30b" {
                m.need_b = Some(30 * GB);
            }
            m
        })
        .collect();
    w.pool.apply(snap(big)).unwrap();
    let b = w.broker.clone();
    let needs =
        json!({ "needs": [{ "task": "speech.transcribe" }, { "task": "text.chat", "model": "ollama/big:30b" }] });
    let g = b.open("app-v".into(), needs, None).unwrap();
    let (kind, why) = no(&g).expect("refused");
    assert_eq!(kind, DeclineKind::Unsupported);
    assert!(why.contains("hybrid"), "{why}");
    let st = b.state();
    assert_eq!((st.leases.len(), st.sessions.len()), (0, 0));
    // The refusal is on the list like any other, with its reason.
    assert_eq!(st.reqs.last().map(|r| r.status), Some(Status::Refused));
}

#[test]
fn a_pipeline_lapses_with_its_leases_close_ends_it_at_once() {
    let mut w = world();
    w.pool.apply(snap(voice_models())).unwrap();
    let b = w.broker.clone();
    let s = session(b.open("app-v".into(), json!({ "preset": "voice" }), None).unwrap());
    assert!(b.beatSession(s.id.clone()).unwrap());
    assert!(!b.beatSession("nope".into()).unwrap());
    // One stage released: the set is the two it still holds.
    b.release(s.leases[0].id.clone()).unwrap();
    assert_eq!(b.state().sessions[0].leases.len(), 2);
    // No beat: the rest lapse, and the session goes with them.
    w.t.advance(Duration::from_millis(LEASE_TTL_MS + 1));
    b.sweep().unwrap();
    assert_eq!((b.state().leases.len(), b.state().sessions.len()), (0, 0));

    let s = session(b.open("app-v".into(), json!({ "preset": "voice" }), None).unwrap());
    assert!(b.close(s.id).unwrap());
    assert_eq!((b.state().leases.len(), b.state().sessions.len()), (0, 0));
}

fn app(id: &str) -> Caller {
    Caller { by: By::User(id.into()), role: Some("app".into()) }
}

#[test]
fn a_proven_app_calls_client_methods_as_itself_only() {
    let mut w = seeded();
    let a = w.t.as_client(&w.broker, app("app-a"));
    assert!(end(&mut w.t, a.ask("app-a".into(), need("video"), json!({ "v": 1, "input": {} }), None)).is_ok());
    assert!(end(&mut w.t, a.ask("app-b".into(), need("text"), text("x"), None)).is_err());
    assert!(end(&mut w.t, a.connect("app-b".into(), need("text"), interactive())).is_err());
    assert!(a.cancel("q1".into()).is_ok());
    assert!(a.models(Some(json!("text.chat"))).is_ok());
    assert!(a.set_max_parallel(9).is_err(), "the panel's alone");
    assert!(a.dropApp("app-b".into()).is_err());
    assert!(a.dropApp("app-a".into()).is_err(), "only aipro drops an app");
    // The panel (no role) calls everything.
    w.broker.set_max_parallel(2).unwrap();
}

#[test]
fn the_door_speaks_for_remote_apps_only() {
    let mut w = seeded();
    let door = Caller { by: By::User("aipro-remote".into()), role: Some("door".into()) };
    let d = w.t.as_client(&w.broker, door);
    let video = || json!({ "v": 1, "input": {} });
    assert!(end(&mut w.t, d.ask("isay@laptop".into(), need("video"), video(), None)).is_ok());
    assert!(end(&mut w.t, d.ask("isay".into(), need("video"), video(), None)).is_err(), "a local app's name");
    assert!(d.dropApp("isay@laptop".into()).is_ok());
    assert!(d.dropApp("isay".into()).is_err());
    assert!(d.forget_app("isay@laptop".into()).is_err());
    assert!(d.cancel("q1".into()).is_ok());
    // A remote app at the door: itself only.
    let r = w.t.as_client(&w.broker, app("isay@laptop"));
    assert!(end(&mut w.t, r.connect("isay@laptop".into(), need("text"), interactive())).is_ok());
    assert!(end(&mut w.t, r.connect("gn@desk".into(), need("text"), interactive())).is_err());
    assert!(r.dropApp("isay@laptop".into()).is_err());
}

fn req(id: &str, app: &str) -> Req {
    Req {
        id: id.into(),
        app: app.into(),
        task: None,
        model: String::new(),
        status: Status::Done,
        pct: 1.0,
        phase: String::new(),
        note: String::new(),
        rate: 0.0,
        avg: 0.0,
        unit: String::new(),
        at: 1,
        end: 2,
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

fn held(app: &str) -> Lease {
    let m = model("mid:8b", 6.0);
    let mut l = lease_of(&m);
    l.app = app.into();
    l
}

fn lease_of(m: &Model) -> Lease {
    let need = aipro_contract::Need { task: Some(aipro_contract::Task::Cap(Cap::Text)), ..Default::default() };
    let served = aipro_pick::pick::served(m, aipro_contract::Task::Cap(Cap::Text), aipro_contract::Why::Quality, "");
    Lease {
        id: "l".into(),
        app: String::new(),
        need,
        task: aipro_contract::Task::Cap(Cap::Text),
        model: m.id.clone(),
        served,
        priority: aipro_contract::Priority::Interactive,
        at: 1,
        beat: 1,
    }
}

#[test]
fn what_a_caller_sees_its_own_work_the_doors_remote_work_the_panel_all() {
    let ses = |app: &str| Session {
        id: app.into(),
        app: app.into(),
        preset: None,
        leases: vec![held(app)],
        at: 1,
        need_b: 0,
    };
    let s = Broker {
        reqs: vec![req("1", "a"), req("2", "b"), req("3", "isay@laptop")],
        leases: vec![held("a"), held("b")],
        sessions: vec![ses("a"), ses("b"), ses("isay@laptop")],
        ..Broker::default()
    };
    let panel = broker_for(&s, &Caller::default());
    assert_eq!((panel.reqs.len(), panel.leases.len(), panel.sessions.len()), (3, 2, 3));
    let mine = broker_for(&s, &app("a"));
    assert_eq!(mine.reqs.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["1"]);
    assert_eq!(mine.leases.iter().map(|l| l.app.as_str()).collect::<Vec<_>>(), ["a"]);
    assert_eq!(mine.sessions.iter().map(|x| x.app.as_str()).collect::<Vec<_>>(), ["a"]);
    assert!(mine.apps.is_empty() && mine.policy.order.is_empty(), "nothing of other apps");
    let door = broker_for(&s, &Caller { by: By::User("aipro-remote".into()), role: Some("door".into()) });
    assert_eq!(door.reqs.iter().map(|r| r.app.as_str()).collect::<Vec<_>>(), ["isay@laptop"]);
    assert_eq!(door.sessions.iter().map(|x| x.app.as_str()).collect::<Vec<_>>(), ["isay@laptop"]);
    let viewer = broker_for(&s, &Caller { by: By::User("x".into()), role: Some("viewer".into()) });
    assert_eq!(viewer, Broker::default());
}

#[test]
fn before_the_first_model_scan_a_need_is_busy_not_unsupported() {
    let mut w = world();
    let g = end(&mut w.t, w.broker.connect("app-a".into(), need("translate"), interactive())).unwrap();
    let Reply::Declined(d) = g else { panic!("served before a scan") };
    assert_eq!((d.kind, d.retry_after_ms), (DeclineKind::Busy, Some(2_000)));
}

#[test]
fn paused_and_solo_held_work_queues_and_wait_0_answers_busy() {
    let mut w = seeded();
    let b = w.broker.clone();
    for a in ["app-a", "app-b"] {
        lease(end(&mut w.t, b.connect(a.into(), need("text"), interactive())).unwrap());
    }
    assert_eq!(b.state().policy.order, ["app-a", "app-b"], "first seen, first");
    b.pause_app("app-b".into(), true).unwrap();
    let x = |id: &str, wait: u64| json!({ "v": 1, "id": id, "input": { "text": "x" }, "wait": wait });
    let now = end(&mut w.t, b.ask("app-b".into(), need("text"), x("n", 0), None)).unwrap();
    assert_eq!(no(&now), Some((DeclineKind::Busy, "paused in aipro")));
    // Waiting: queued with the reason, then dropped when its wait runs out.
    let mut later = b.ask("app-b".into(), need("text"), x("q", 300), None).unwrap();
    assert_eq!(status(&b, "q"), Some(Status::Queued));
    assert_eq!(b.state().reqs.iter().find(|r| r.id == "q").map(|r| r.note.as_str()), Some("paused in aipro"));
    w.t.advance(Duration::from_millis(300));
    let done = later.now().expect("dropped once its wait ran out").unwrap();
    assert_eq!(no(&done).map(|x| x.1), Some("paused in aipro"));
    b.solo_app(Some("app-b".into())).unwrap(); // solo beats its own pause; everyone else waits
    let a = end(&mut w.t, b.ask("app-a".into(), need("text"), x("a", 0), None)).unwrap();
    assert_eq!(no(&a).map(|x| x.1), Some("aipro serves only app-b right now"));
    b.move_app("app-b".into(), -1).unwrap();
    assert_eq!(b.state().policy.order, ["app-b", "app-a"]);
    b.forget_app("app-b".into()).unwrap();
    let p = b.state().policy.clone();
    assert_eq!((p.order, p.solo), (vec!["app-a".to_string()], None));
}

#[test]
fn the_queue_limit_and_moving_a_queued_request() {
    let mut w = seeded();
    let b = w.broker.clone();
    assert_eq!(b.state().max_wait_ms, 86_400_000, "a day unless the user says");
    assert!(b.set_max_wait(59_999).is_err());
    b.set_max_wait(3_600_000).unwrap();
    assert_eq!(b.state().max_wait_ms, 3_600_000);
    lease(end(&mut w.t, b.connect("app-a".into(), need("text"), interactive())).unwrap());
    b.pause_app("app-a".into(), true).unwrap();
    let mut asks: Vec<_> = ["q1", "q2"]
        .map(|id| {
            let req = json!({ "v": 1, "id": id, "input": { "text": "x" }, "wait": 300 });
            b.ask("app-a".into(), need("text"), req, None).unwrap()
        })
        .into();
    let boost = |id: &str| b.state().reqs.iter().find(|r| r.id == id).and_then(|r| r.boost).unwrap();
    b.reorder("q2".into(), 1).unwrap();
    assert!(boost("q2") > boost("q1"));
    b.reorder("q2".into(), -1).unwrap();
    assert!(boost("q2") < boost("q1"));
    assert!(b.reorder("nope".into(), 1).is_err());
    w.t.advance(Duration::from_millis(300));
    for a in &mut asks {
        assert_eq!(a.now().unwrap().map(|r| no(&r).map(|x| x.0)), Ok(Some(DeclineKind::Busy)));
    }
}

#[test]
fn a_queued_request_cancelled_leaves_at_its_next_look() {
    let mut w = seeded();
    let b = w.broker.clone();
    lease(end(&mut w.t, b.connect("app-a".into(), need("text"), interactive())).unwrap());
    b.pause_app("app-a".into(), true).unwrap();
    let mut q = b.ask("app-a".into(), need("text"), text("q"), None).unwrap();
    assert_eq!(status(&b, "q"), Some(Status::Queued));
    assert!(b.cancel("q".into()).unwrap());
    assert!(!b.cancel("nope".into()).unwrap());
    w.t.settle();
    let r = q.now().expect("answered").unwrap();
    assert_eq!(no(&r).map(|x| x.1), Some("cancelled"));
    assert_eq!(status(&b, "q"), Some(Status::Cancelled));
    assert!(b.state().cancelling.is_empty());
}

/// Resuming the app does not wake its queue, so the cancel's own look finds nothing in the way: the
/// request must leave then, not start for nobody.
#[test]
fn a_queued_request_cancelled_when_it_could_start_never_starts() {
    let mut w = seeded();
    let b = w.broker.clone();
    lease(end(&mut w.t, b.connect("app-a".into(), need("text"), interactive())).unwrap());
    b.pause_app("app-a".into(), true).unwrap();
    let mut q = b.ask("app-a".into(), need("text"), text("q"), None).unwrap();
    b.pause_app("app-a".into(), false).unwrap();
    assert_eq!(status(&b, "q"), Some(Status::Queued));
    assert!(b.cancel("q".into()).unwrap());
    w.t.settle();
    let r = q.now().expect("answered").unwrap();
    assert_eq!(no(&r).map(|x| x.1), Some("cancelled"));
    let ran = b.state().reqs.iter().find(|r| r.id == "q").map(|r| (r.status, r.ran));
    assert_eq!(ran, Some((Status::Cancelled, None)), "it never ran");
}

#[test]
fn twins_once_aipros_copy_of_an_ollama_model_steps_aside_while_ollama_serves_it() {
    let m = |id: &str, ready: bool, same: Option<&str>| {
        let mut x = Model::new(id, RuntimeId::Llama, ready);
        (x.id, x.same) = (id.into(), same.map(String::from));
        x
    };
    let up =
        vec![m("ollama/g:12b", true, None), m("llama/g:12b", true, Some("ollama/g:12b")), m("llama/x", true, None)];
    assert_eq!(twins_once(&up).iter().map(|x| x.id.as_str()).collect::<Vec<_>>(), ["ollama/g:12b", "llama/x"]);
    let down = vec![m("ollama/g:12b", false, None), m("llama/g:12b", true, Some("ollama/g:12b"))];
    assert_eq!(twins_once(&down).iter().map(|x| x.id.as_str()).collect::<Vec<_>>(), ["ollama/g:12b", "llama/g:12b"]);
}

#[test]
fn past_100_requests_the_oldest_finished_ones_are_trimmed() {
    let mut w = seeded();
    let b = w.broker.clone();
    for _ in 0..102 {
        let g = end(&mut w.t, b.connect("app-a".into(), need("video"), Some(json!("background")))).unwrap();
        assert_eq!(no(&g).map(|x| x.0), Some(DeclineKind::Unsupported));
    }
    w.t.advance(Duration::from_secs(5)); // the sweep's turn: never in the commit that adds one
    assert_eq!(b.state().reqs.len(), 100);
}

#[test]
fn a_request_live_when_aipro_stopped_comes_back_failed() {
    let _x = aio::testing::exclusive();
    let mut t = TestCells::new();
    let mut live = req("r1", "app-a");
    (live.status, live.end) = (Status::Active, 0);
    let data = aio::serde_json::to_value(Broker { reqs: vec![live, req("r2", "app-a")], ..Broker::default() }).unwrap();
    let b = t.saved::<Broker>(8, data).unwrap();
    let st = b.state();
    let r1 = &st.reqs[0];
    assert_eq!((r1.status, r1.note.as_str(), r1.end), (Status::Failed, "aipro restarted", r1.at));
    assert_eq!(st.reqs[1].status, Status::Done);
}

#[test]
fn models_refuses_a_task_it_doesnt_know() {
    let w = seeded();
    let e = w.broker.models(Some(json!("dance"))).unwrap_err();
    assert!(e.why.starts_with("a task: "), "{e}");
    assert!(!w.broker.models(Some(json!("text.chat"))).unwrap().is_empty());
    assert!(!w.broker.models(None).unwrap().is_empty());
}

#[test]
fn panel_settings_check_their_ranges() {
    let w = seeded();
    let b = &w.broker;
    assert!(b.set_max_parallel(0).is_err());
    b.set_max_parallel(2).unwrap();
    assert!(b.move_app("app-a".into(), 2).is_err());
    assert!(b.reorder("q".into(), 0).is_err());
    assert!(b.solo_app(Some("bad app!".into())).is_err());
    assert!(w.pool.set_reserve("nvidia:0".into(), 257 * (1 << 30)).is_err());
    assert!(w.pool.set_context(1_000).is_err());
    assert_eq!(w.pool.state().context, 262_144, "the default");
    w.pool.set_context(524_288).unwrap();
    assert_eq!(w.pool.state().context, 524_288);
    w.pool.set_context(262_144).unwrap(); // the policy is the process's: as found
    assert_eq!(b.state().max_parallel, 2);
}

#[test]
fn the_pool_tells_the_broker_its_models_then_its_hardware_alone() {
    let w = world();
    assert_eq!(w.broker.state().pool.at, 0);
    w.pool.apply(snap(models())).unwrap();
    let seen = w.broker.state().pool.clone();
    assert_eq!((seen.at, seen.models.len()), (1, 6));
    assert_eq!(seen.endpoints.get("ollama").map(String::as_str), Some("http://127.0.0.1:1"));
    let mut s = snap(models());
    (s.at, s.hw.gpus[0].used_b) = (2, 9 * GB);
    w.pool.apply(s).unwrap();
    let st = w.broker.state();
    assert_eq!((st.pool.at, st.pool.hw.gpus[0].used_b), (2, 9 * GB));
    assert!(Arc::ptr_eq(&st.pool.models, &seen.models) || *st.pool.models == *seen.models);
}

#[test]
fn ask_answers_a_responses_wire_shape() {
    let mut w = seeded();
    let r: Response =
        end(&mut w.t, w.broker.ask("app-a".into(), need("video"), json!({ "v": 1, "input": {} }), None)).unwrap();
    let v = aio::serde_json::to_value(&r).unwrap();
    assert_eq!((v["v"].clone(), v["ok"].clone(), v["kind"].clone()), (json!(1), json!(false), json!("unsupported")));
}

/// What `describe()` lists for `who`: the methods its rules let in with no arguments (aio-rs's
/// `methods_for`, as aio's `callerMay(user, name)` with none).
fn described(who: &Caller) -> std::collections::BTreeSet<String> {
    let b = Broker::default();
    let ok = |m: &&&str| aio::Cell::allow(&b, who, m, &Value::Null).is_ok();
    <Broker as aio::Cell>::METHODS.iter().filter(ok).map(|m| m.to_string()).collect()
}

/// aio's `CLIENT`.
fn client() -> std::collections::BTreeSet<String> {
    aipro_sched::remote::CLIENT.iter().map(|m| m.to_string()).collect()
}

#[test]
fn describe_lists_what_aios_listed_per_role() {
    let door = Caller { by: By::User("aipro-remote".into()), role: Some("door".into()) };
    assert_eq!(described(&app("app-a")), client(), "an app: the client methods, `ask`/`connect`/`open` among them");
    let mut door_set = client();
    door_set.extend(["dropApp", "dropQueued"].map(String::from));
    assert_eq!(described(&door), door_set, "the door: those, and ending a remote app's leases");
    // aio's panel (no role) was let into every method; aio-rs's panel calls its cells in-process,
    // so a caller with no role gets the client methods over the wire.
    assert_eq!(described(&Caller::default()), client());
}

#[test]
fn as_itself_is_checked_in_the_method_and_refused_as_access_denied() {
    let mut w = seeded();
    let a = w.t.as_client(&w.broker, app("app-a"));
    for e in [
        end(&mut w.t, a.ask("app-b".into(), need("text"), text("x"), None)).unwrap_err(),
        end(&mut w.t, a.connect("app-b".into(), need("text"), interactive())).unwrap_err(),
        a.open("app-b".into(), json!({ "preset": "voice" }), None).unwrap_err(),
    ] {
        assert_eq!(e.code, Some(aio::Code::AccessDenied), "{e}");
        assert!(e.why.ends_with("is refused by caller_may"), "{e}");
    }
    let door = Caller { by: By::User("aipro-remote".into()), role: Some("door".into()) };
    let e = w.t.as_client(&w.broker, door).dropApp("isay".into()).unwrap_err();
    assert_eq!(
        (e.code, e.why.as_str()),
        (Some(aio::Code::AccessDenied), "access denied: `dropApp` is refused by caller_may")
    );
    assert_eq!(a.dropApp("app-a".into()).unwrap_err().code, Some(aio::Code::AccessDenied), "the door's alone");
    assert!(w.broker.state().reqs.is_empty(), "refused before anything was recorded");
}

#[test]
fn a_restart_ends_leases_turns_and_cancels() {
    let _x = aio::testing::exclusive();
    let mut t = TestCells::new();
    let mut b = Broker { leases: vec![held("app-a")], ..Broker::default() };
    b.share.pass.insert("app-a".into(), 3);
    (b.cancelling, b.told) = ([String::from("q")].into(), [String::from("m")].into());
    b.waited.insert("m".into(), "busy".into());
    let saved = t.saved::<Broker>(8, aio::serde_json::to_value(b).unwrap()).unwrap().state();
    assert!(saved.leases.is_empty() && saved.share.pass.is_empty());
    assert!(saved.cancelling.is_empty() && saved.told.is_empty() && saved.waited.is_empty());
    // aio's own saved broker has none of them: it boots all the same.
    let aio_saved = json!({ "apps": {}, "reqs": [], "maxParallel": 2, "maxWaitMs": 60_000, "loadMs": {} });
    assert_eq!(t.saved::<Broker>(8, aio_saved).unwrap().state().max_parallel, 2);
}

#[test]
fn a_reused_id_is_a_new_request_never_a_second_live_one() {
    let mut w = seeded();
    let b = w.broker.clone();
    b.pause_app("app-a".into(), true).unwrap();
    let mut q = b.ask("app-a".into(), need("text"), text("q"), None).unwrap();
    assert!(b.cancel("q".into()).unwrap());
    w.t.settle();
    assert!(q.now().is_some());
    assert_eq!(status(&b, "q"), Some(Status::Cancelled));
    // The finished row makes way: the new request is the one row under its id.
    let _q = b.ask("app-a".into(), need("text"), text("q"), None).unwrap();
    let rows = || b.state().reqs.iter().filter(|r| r.id == "q").count();
    assert_eq!((rows(), status(&b, "q")), (1, Some(Status::Queued)));
    // A live id: refused, for its own app and any other.
    let other = w.t.as_client(&w.broker, app("app-b"));
    for r in [
        end(&mut w.t, b.ask("app-a".into(), need("text"), text("q"), None)).unwrap(),
        end(&mut w.t, other.ask("app-b".into(), need("text"), text("q"), None)).unwrap(),
    ] {
        let (kind, why) = no(&r).expect("refused");
        assert_eq!(kind, DeclineKind::Failed);
        assert!(why.contains("request q is already queued or running"), "{why}");
    }
    assert_eq!((rows(), status(&b, "q")), (1, Some(Status::Queued)), "the live one untouched");
    let ids: Vec<String> = b.state().reqs.iter().map(|r| r.id.clone()).collect();
    assert_eq!(ids.iter().collect::<std::collections::BTreeSet<_>>().len(), ids.len(), "{ids:?}");
    assert!(b.cancel("q".into()).unwrap());
    w.t.settle();
}

#[test]
fn a_restored_store_keeps_one_row_per_id() {
    let _x = aio::testing::exclusive();
    let mut t = TestCells::new();
    let mut ghost = req("q", "app-a");
    ghost.status = Status::Queued;
    let b = Broker { reqs: vec![req("q", "app-a"), req("r", "app-a"), ghost], ..Broker::default() };
    let saved = t.saved::<Broker>(8, aio::serde_json::to_value(b).unwrap()).unwrap().state();
    let rows: Vec<(&str, Status)> = saved.reqs.iter().map(|r| (r.id.as_str(), r.status)).collect();
    assert_eq!(rows, [("r", Status::Done), ("q", Status::Failed)], "the last row of an id stays");
}

#[test]
fn an_app_cancels_and_pauses_only_its_own_requests() {
    let mut w = seeded();
    let b = w.broker.clone();
    b.pause_app("app-a".into(), true).unwrap();
    b.pause_app("isay@laptop".into(), true).unwrap();
    let _q = b.ask("app-a".into(), need("text"), text("q"), None).unwrap();
    let _r = b.ask("isay@laptop".into(), need("text"), text("r"), None).unwrap();
    let door = w.t.as_client(&w.broker, Caller { by: By::User("aipro-remote".into()), role: Some("door".into()) });
    let (a, other) = (w.t.as_client(&w.broker, app("app-a")), w.t.as_client(&w.broker, app("app-b")));
    let denied = |e: aio::Rejected, name: &str| {
        assert_eq!(e.code, Some(aio::Code::AccessDenied), "{e}");
        assert_eq!(e.why, format!("access denied: `{name}` is refused: another app's request"));
    };
    denied(other.cancel("q".into()).unwrap_err(), "cancel");
    denied(end(&mut w.t, other.pause_request("q".into(), true)).unwrap_err(), "pause");
    denied(door.cancel("q".into()).unwrap_err(), "cancel");
    denied(a.cancel("r".into()).unwrap_err(), "cancel");
    assert_eq!((status(&b, "q"), status(&b, "r")), (Some(Status::Queued), Some(Status::Queued)));
    assert!(b.state().cancelling.is_empty(), "nothing refused was cancelled");
    assert!(!end(&mut w.t, a.pause_request("q".into(), true)).unwrap(), "its own: no media job to hold");
    assert!(a.cancel("q".into()).unwrap(), "its own");
    assert!(door.cancel("r".into()).unwrap(), "a remote app's, at the door");
    assert!(!other.cancel("nope".into()).unwrap(), "none such");
    w.t.settle();
    assert_eq!((status(&b, "q"), status(&b, "r")), (Some(Status::Cancelled), Some(Status::Cancelled)));
}

#[test]
fn the_panel_cancels_any_request() {
    let mut w = seeded();
    let b = w.broker.clone();
    b.pause_app("app-a".into(), true).unwrap();
    let _q = b.ask("app-a".into(), need("text"), text("q"), None).unwrap();
    assert!(b.cancel("q".into()).unwrap());
    w.t.settle();
    assert_eq!(status(&b, "q"), Some(Status::Cancelled));
}

#[test]
fn pause_holds_only_a_live_media_request() {
    let mut w = world();
    let mut media = req("m1", "app-a");
    (media.model, media.status, media.end, media.note) = ("media/x".into(), Status::Active, 0, "paused".into());
    let mut other = req("o1", "app-a");
    (other.model, other.status, other.end) = ("ollama/mid:8b".into(), Status::Active, 0);
    let mut over = req("d1", "app-a");
    over.model = "media/x".into();
    let mut waits = req("w1", "app-a");
    (waits.model, waits.status, waits.end) = ("media/x".into(), Status::Queued, 0);
    let b = w.t.seeded::<Broker>(json!({ "reqs": [media, other, over, waits] }));
    assert!(!end(&mut w.t, b.pause_request("w1".into(), false)).unwrap(), "another's job is not its to resume");
    for id in ["o1", "d1", "w1", "nope"] {
        assert!(!end(&mut w.t, b.pause_request(id.into(), true)).unwrap(), "{id}: nothing to hold");
    }
    // No media job runs on this machine: nothing held; resuming always lets go.
    assert!(!end(&mut w.t, b.pause_request("m1".into(), true)).unwrap());
    assert_eq!(b.state().reqs[0].note, "paused", "unchanged when nothing was held");
    assert!(end(&mut w.t, b.pause_request("m1".into(), false)).unwrap());
    assert_eq!(b.state().reqs[0].note, "", "resumed");
}

#[test]
fn tokens_asks_the_media_engine() {
    let mut w = world();
    let b = w.broker.clone();
    let e = end(&mut w.t, b.tokens("media/nope".into(), "a prompt".into())).unwrap_err();
    assert_eq!(e.why, "media/nope is not a media model");
    let media = aipro_media::catalog::CATALOG.iter().find(|e| e.media.is_some()).expect("a media model in the catalog");
    let e = end(&mut w.t, b.tokens(format!("media/{}", media.id), "a prompt".into())).unwrap_err();
    assert_eq!(e.why, "the media engine is not set up yet (it sets up on first use)");
    assert_eq!(w.t.failures().len(), 2, "both refusals, heard by their caller");
}

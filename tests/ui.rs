//! The panel, headless (aio's tests/ui.test.tsx): each tab from a seeded state,
//! the tabs' navigation, and that each action calls its cell's method. The
//! methods are stubs until the cell port, so a call's answer is their refusal.
use std::collections::BTreeMap;

use aio::serde_json::to_value;
use aio::testing::{Mount, TestUi, seeded_source};
use aipro::broker::{AppStat, Broker};
use aipro::pool::{Download, Pool};
use aipro::remote::Remote;
use aipro::ui::cells::{broker, pool, remote};
use aipro::ui::live::epoch_ms;
use aipro_contract::{Cap, Lease, Need, Preset, Priority, Quality, Req, Served, Session, Status, Task, TaskId, Why};
use aipro_io::probe::Runtime;
use aipro_pick::models::{Model, RuntimeId, Store, tasks_of};
use aipro_runners::hw::{Gpu, Hw};
use aipro_sched::engine::{EngineInfo, EngineState};
use aipro_sched::remote::RemoteApp;

const GB: u64 = 1_000_000_000;

/// tests/_fixtures.ts: a model of Ollama's, its tasks from its name.
fn model(name: &str, size_gb: f64) -> Model {
    let mut m = Model::new(name, RuntimeId::Ollama, true);
    m.tasks = tasks_of(name, &[]);
    m.size_b = (size_gb * GB as f64) as u64;
    m
}

/// One 24 GB GPU driving a monitor, 64 GB of RAM.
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

fn seed_pool() -> Pool {
    let rt = Runtime {
        id: "ollama".into(),
        name: "Ollama".into(),
        endpoint: "http://127.0.0.1:1".into(),
        up: true,
        error: None,
    };
    Pool { hw: hw(), runtimes: vec![rt], models: models(), at: 1, ..Pool::default() }
}

fn app(id: &str, first: u64, last: u64) -> (String, AppStat) {
    (id.into(), AppStat { id: id.into(), first, last, ..AppStat::default() })
}

fn req(id: &str, app: &str, status: Status, note: &str) -> Req {
    Req {
        id: id.into(),
        app: app.into(),
        task: Some(Task::Cap(Cap::Video)),
        model: String::new(),
        status,
        pct: -1.0,
        phase: String::new(),
        note: note.into(),
        rate: 0.0,
        avg: 0.0,
        unit: String::new(),
        at: epoch_ms() - 1_000,
        end: if status == Status::Queued { 0 } else { epoch_ms() },
        boost: None,
        ran: None,
        priority: Some(Priority::Interactive),
    }
}

/// The panel on these cells' states.
fn mount(p: Pool, b: Broker, r: Remote) -> TestUi {
    let (p, b, r) = (to_value(p).unwrap(), to_value(b).unwrap(), to_value(r).unwrap());
    Mount::default()
        .before(move || {
            *pool::HANDLE.write() = seeded_source(p.clone());
            *broker::HANDLE.write() = seeded_source(b.clone());
            *remote::HANDLE.write() = seeded_source(r.clone());
        })
        .app(aipro::App)
}

fn panel(p: Pool) -> TestUi {
    mount(p, Broker::default(), Remote::default())
}

/// Every text the window shows, sidebar and page.
fn shows(ui: &mut TestUi, text: &str) -> bool {
    ui.text("css=.shell").contains(text)
}

fn refused(ui: &mut TestUi, method: &str) {
    assert_eq!(ui.failures(), [format!("{method}: not ported yet")]);
}

#[test]
fn overview_then_tasks_use_a_model_and_back_to_auto() {
    let mut ui = panel(seed_pool());
    ui.until_contains("css=.main", "VRAM · all GPUs");
    assert!(ui.present("load"), "load chart behind the numbers");
    assert_eq!(ui.text("css=.main h1"), "Overview");
    ui.click("tab-tasks");
    ui.until_contains("css=.main", "Translate");
    ui.click("use:text.translate:ollama/big:30b");
    refused(&mut ui, "prefer");

    let mut p = seed_pool();
    p.preferred = BTreeMap::from([(TaskId::TextTranslate, "ollama/big:30b".to_string())]);
    let mut ui = panel(p);
    ui.click("tab-tasks");
    ui.click("auto:text.translate");
    refused(&mut ui, "prefer");
}

#[test]
fn tasks_fold_cloud_and_on_disk_models_behind_one_row() {
    let mut ui = panel(seed_pool());
    ui.click("tab-tasks");
    assert!(ui.text("css=.main .pg-sub").ends_with("tasks can run on this machine. Apps ask for a task or a model."));
    assert_eq!(ui.text("more:text.chat"), "1 cloud");
    assert!(ui.absent("css=[data-t='use:text.chat:ollama/giant:cloud']"), "folded");
    ui.click("more:text.chat");
    assert_eq!(ui.text("more:text.chat"), "Show less");
    assert!(ui.present("use:text.chat:ollama/giant:cloud"));
}

#[test]
fn default_models_choose_one_per_task_then_back_to_recommended() {
    let mut ui = panel(seed_pool());
    ui.click("tab-default models");
    ui.until_contains("css=.main", "Recommended — ");
    assert_eq!(ui.value("default:text.translate"), "");
    ui.select("default:text.translate", "ollama/mid:8b");
    refused(&mut ui, "prefer");

    let mut p = seed_pool();
    p.preferred = BTreeMap::from([(TaskId::TextTranslate, "ollama/mid:8b".to_string())]);
    let mut ui = panel(p);
    ui.click("tab-default models");
    ui.until_contains("css=.main", "your choice");
    assert_eq!(ui.value("default:text.translate"), "ollama/mid:8b");
    ui.click("reset:text.translate");
    refused(&mut ui, "prefer");
}

#[test]
fn requests_list_refusals_and_the_filter_shows_only_them() {
    let now = epoch_ms();
    let b = Broker {
        apps: BTreeMap::from([app("app-x", now, now)]),
        reqs: vec![req("r1", "app-x", Status::Refused, "no model can do \"video\" here")],
        ..Broker::default()
    };
    let mut ui = mount(seed_pool(), b, Remote::default());
    ui.click("tab-requests");
    ui.until_contains("css=.main", "app-x");
    assert!(shows(&mut ui, "Refused"));
    assert_eq!(ui.text("css=.main .pg-sub"), "0 active · 1 kept");
    ui.click("filter-closed");
    assert!(!ui.text("css=.main").contains("app-x"));
    ui.click("filter-refused");
    assert!(ui.text("css=.main").contains("app-x"));
    ui.click("tab-apps");
    ui.until_contains("css=.main", "connected");
}

#[test]
fn requests_reorder_cancel_and_clear_call_the_broker() {
    let b = Broker {
        reqs: vec![req("q1", "app-a", Status::Queued, ""), req("q2", "app-b", Status::Queued, "")],
        ..Broker::default()
    };
    let mut ui = mount(seed_pool(), b, Remote::default());
    assert_eq!(ui.text("tab-requests"), "Requests2", "the badge counts live requests");
    ui.click("tab-requests");
    assert_eq!(ui.count(".main .w-pos"), 2, "one queue, numbered");
    assert!(ui.text("css=.main").contains("#2"));
    ui.click("next:q1");
    refused(&mut ui, "reorder");
    ui.click("later:q2");
    refused(&mut ui, "reorder");
    assert_eq!(ui.attr("cancel:q1", "aria-label").as_deref(), Some("Drop"));
    ui.click("cancel:q1");
    refused(&mut ui, "cancel");
    ui.click("clear-done");
    refused(&mut ui, "clear_done");
}

#[test]
fn settings_gpu_reserve_defaults_to_4_gb_on_a_display_gpu() {
    let mut ui = panel(seed_pool());
    ui.click("tab-settings");
    ui.until_contains("css=.main", "GPU memory kept free");
    assert_eq!(ui.value("reserve:nvidia:0"), "4");
    ui.select("reserve:nvidia:0", "8");
    refused(&mut ui, "set_reserve");
    assert_eq!(ui.value("max-wait"), "86400000", "a day by default");
    ui.select("max-wait", "3600000");
    refused(&mut ui, "set_max_wait");
}

#[test]
fn every_tab_renders() {
    let mut ui = panel(seed_pool());
    for (tab, title, text) in [
        ("tab-overview", "Overview", "Models in memory"),
        ("tab-requests", "Requests", "No requests here yet."),
        ("tab-tasks", "Tasks", "Translate"),
        ("tab-default models", "Default Models", "Recommended — "),
        ("tab-models", "Models", "small:2b"),
        ("tab-engines", "Engines", "Ollama"),
        ("tab-apps", "Apps", "No app has asked for AI yet."),
        ("tab-hardware", "Hardware", "GPU"),
        ("tab-settings", "Settings", "GPU memory kept free"),
    ] {
        ui.click(tab);
        assert_eq!(ui.text("css=.main h1"), title);
        assert!(ui.text("css=.main").contains(text), "{tab}: {text}");
        assert_eq!(ui.attr(tab, "aria-current").as_deref(), Some("page"), "{tab} is the current one");
        assert_eq!(ui.count(".tab.active"), 1);
    }
}

#[test]
fn apps_reorder_pause_and_solo_call_the_broker() {
    let now = epoch_ms();
    let b = Broker { apps: BTreeMap::from([app("app-a", 1, now), app("app-b", 2, now)]), ..Broker::default() };
    let mut ui = mount(seed_pool(), b, Remote::default());
    ui.click("tab-apps");
    ui.until_contains("css=.main", "app-b");
    assert!(ui.disabled("up:app-a"), "the first can't go higher");
    assert!(ui.disabled("down:app-b"), "the last can't go lower");
    ui.click("up:app-b");
    refused(&mut ui, "move_app");
    ui.click("pause:app-a");
    refused(&mut ui, "pause_app");
    ui.click("solo:app-b");
    refused(&mut ui, "solo_app");
    assert!(ui.absent("forget:app-a"), "a connected app stays");

    let mut b = Broker { apps: BTreeMap::from([app("app-a", 1, 1), app("app-b", 2, now)]), ..Broker::default() };
    b.policy.paused = vec!["app-a".into()];
    b.policy.solo = Some("app-b".into());
    let mut ui = mount(seed_pool(), b, Remote::default());
    ui.click("tab-apps");
    ui.until_contains("css=.main", "Serve everyone");
    assert_eq!(ui.text("pause:app-a"), "Resume");
    assert_eq!(ui.text("solo:app-b"), "End solo");
    ui.click("solo-off");
    refused(&mut ui, "solo_app");
    ui.click("forget:app-a");
    refused(&mut ui, "forget_app");
}

fn lease(id: &str, app: &str, m: &Model, task: Cap) -> Lease {
    let served = Served {
        model: m.id.clone(),
        name: m.name.clone(),
        engine: m.runtime.as_str().into(),
        task: Task::Cap(task),
        why: Why::Quality,
        note: String::new(),
        tier: Quality::Normal,
        paid: false,
        loaded: true,
        size_b: m.size_b,
        params: String::new(),
        quant: String::new(),
    };
    let need = Need { task: Some(Task::Cap(task)), ..Need::default() };
    Lease {
        id: id.into(),
        app: app.into(),
        need,
        task: Task::Cap(task),
        model: m.id.clone(),
        served,
        priority: Priority::Interactive,
        at: 1,
        beat: 1,
    }
}

#[test]
fn apps_a_pipeline_is_one_held_set_and_its_models_say_who_holds_them() {
    let mut whisper = Model::new("ggml-large-v3-turbo", RuntimeId::Whisper, true);
    (whisper.id, whisper.tasks, whisper.size_b, whisper.need_b, whisper.loaded) =
        ("whisper/ggml-large-v3-turbo".into(), vec![Cap::Transcribe], 1_500_000_000, Some(3 * GB), true);
    let mut kokoro = Model::new("kokoro", RuntimeId::Speech, true);
    (kokoro.id, kokoro.tasks, kokoro.size_b, kokoro.langs, kokoro.loaded) =
        ("speech/kokoro".into(), vec![Cap::Speech], 300_000_000, Some(vec!["en".into()]), true);
    let mut p = seed_pool();
    p.models.extend([whisper.clone(), kokoro.clone()]);
    let leases = vec![lease("l1", "app-v", &whisper, Cap::Transcribe), lease("l2", "app-v", &kokoro, Cap::Speech)];
    let session = Session {
        id: "s1".into(),
        app: "app-v".into(),
        preset: Some(Preset::Voice),
        leases: leases.clone(),
        at: 1,
        need_b: 3 * GB,
    };
    let now = epoch_ms();
    let b =
        Broker { apps: BTreeMap::from([app("app-v", 1, now)]), leases, sessions: vec![session], ..Broker::default() };
    let mut ui = mount(p, b, Remote::default());
    ui.click("tab-apps");
    // The set is one row: the preset, how many models it holds, its size; then a row per stage.
    ui.until_contains("css=.main", "voice");
    assert!(shows(&mut ui, "2 models held together"));
    assert!(shows(&mut ui, "whisper/ggml-large-v3-turbo · speech/kokoro"));
    ui.click("tab-models");
    ui.click("models-loaded");
    ui.until_contains("css=.main", "held · app-v");
}

#[test]
fn models_downloads_listed_apart_with_progress_and_cancel_own_models_deletable() {
    let mut get = model("get:1b", 1.0);
    (get.id, get.download_b) = ("llama/get-1b".into(), Some(GB));
    let mut mine = model("mine:1b", 1.0);
    (mine.id, mine.store, mine.path) = ("llama/mine-1b".into(), Some(Store::Own), Some("/x".into()));
    let mut p = seed_pool();
    p.models.extend([get, mine]);
    p.downloads = BTreeMap::from([("llama/get-1b".into(), Download { pct: 0.4, note: "0.4 of 1 GB".into() })]);
    let mut ui = panel(p);
    ui.click("tab-models");
    ui.until_contains("css=.main", "llama/mine-1b");
    assert!(ui.present("delete:llama/mine-1b"));
    assert!(!ui.text("css=.main").contains("llama/get-1b"), "downloads stay off the Local list");
    ui.click("delete:llama/mine-1b");
    refused(&mut ui, "remove");
    ui.click("models-get");
    ui.until_contains("css=.main", "40%");
    assert!(ui.present("cancel:llama/get-1b"));
    assert!(!ui.text("css=.main").contains("llama/mine-1b"), "on-disk models stay off Download");
    ui.click("cancel:llama/get-1b");
    refused(&mut ui, "cancel_download");
    ui.click("models-all");
    ui.click("load:ollama/small:2b");
    refused(&mut ui, "set_loaded");
}

#[test]
fn engines_start_stop_and_show_their_log() {
    let engine = |id: &str, state| EngineInfo {
        id: id.into(),
        name: id.to_uppercase(),
        tasks: vec![Cap::Transcribe],
        state,
        note: "ready to start".into(),
        home: "/engines/x".into(),
        adopted: false,
        startable: true,
        loaded: vec![],
        log: vec![],
    };
    let mut p = seed_pool();
    p.engines = vec![engine("whisper", EngineState::Stopped), engine("speech", EngineState::Ready)];
    let mut ui = panel(p);
    ui.click("tab-engines");
    ui.click("start:whisper");
    refused(&mut ui, "set_engine");
    ui.click("stop:speech");
    refused(&mut ui, "set_engine");
    assert!(ui.absent("text=no output yet"));
    ui.click("LogWhisperButton");
    assert!(ui.present("text=no output yet"));
    assert_eq!(ui.text("css=.main .row:has(.disc.open) b"), "WHISPER");
}

#[test]
fn settings_apps_on_other_machines_address_keys_revoke() {
    let r = Remote {
        allowed: true,
        port: 7843,
        apps: vec![RemoteApp { app: "isay@laptop".into(), at: 1 }],
        running: true,
        note: String::new(),
        addresses: vec!["192.0.2.10".into()],
        cert_dir: "/certs".into(),
    };
    let mut ui = mount(seed_pool(), Broker::default(), r);
    ui.click("tab-settings");
    ui.until_contains("css=.main", "Apps on other machines");
    assert!(shows(&mut ui, "https://192.0.2.10:7843"), "the address remote apps use");
    assert!(shows(&mut ui, "key since 1/1/1970"));
    ui.click("revoke:isay@laptop");
    refused(&mut ui, "remove_app");
    assert!(ui.disabled("remote-add"), "a name first");
    ui.type_text("remote-name", "isay@desk");
    ui.click("remote-add");
    refused(&mut ui, "add_app");
    assert!(ui.absent("remote-hide-key"), "no key shown for a key aipro didn't take");
    ui.uncheck("remote-allow");
    refused(&mut ui, "allow");
    ui.set_value("remote-port", "7850");
    ui.blur("remote-port");
    refused(&mut ui, "set_port");
}

#[test]
fn the_sidebar_and_overview_say_what_runs() {
    let mut p = seed_pool();
    p.models[1].loaded = true;
    let mut running = req("a1", "app-a", Status::Active, "");
    (running.model, running.end) = ("ollama/mid:8b".into(), 0);
    let b = Broker { reqs: vec![running, req("q1", "app-b", Status::Queued, "")], ..Broker::default() };
    let mut ui = mount(p, b, Remote::default());
    assert_eq!(ui.text("side-now"), "1 running on mid:8b · 1 queued");
    assert_eq!(ui.text("now"), "1 running on mid:8b · 1 queued");
    assert_eq!(ui.text("tab-models"), "Models1", "one loaded");
    assert!(ui.text("css=.side-foot").contains("VRAM 8% · 2 active"));
    assert!(shows(&mut ui, "Queue · 1"));
    assert!(shows(&mut ui, "1 running"), "the model's row says it serves");
}

/// Marks an element in the page; a later `marked` says whether it is still the same one.
fn mark(ui: &mut TestUi, handle: &str) {
    ui.eval(&format!("document.querySelector('[data-t=\"{handle}\"]').aiproMark = 1"));
}

fn marked(ui: &mut TestUi, handle: &str) -> bool {
    ui.eval(&format!("document.querySelector('[data-t=\"{handle}\"]').aiproMark === 1"))
        == aio::serde_json::Value::Bool(true)
}

#[test]
fn a_probe_redraws_values_but_keeps_the_controls() {
    let mut ui = panel(seed_pool());
    ui.click("tab-settings");
    mark(&mut ui, "reserve:nvidia:0");
    let mut p = seed_pool();
    p.hw.gpus[0].used_b = 9 * GB;
    p.models[0].loaded = true;
    let probed = to_value(p).unwrap();
    ui.run(move || *pool::HANDLE.write() = seeded_source(probed.clone()));
    assert!(marked(&mut ui, "reserve:nvidia:0"), "the GPU's select stays while its numbers move");
    ui.click("tab-default models");
    mark(&mut ui, "default:text.chat");
    ui.run(|| *pool::HANDLE.write() = seeded_source(to_value(seed_pool()).unwrap()));
    assert!(marked(&mut ui, "default:text.chat"));

    // A request's progress moves its row's numbers, not its buttons.
    let mut r = req("a1", "app-a", Status::Active, "");
    (r.end, r.pct) = (0, 0.2);
    let b = |r: &Req| to_value(Broker { reqs: vec![r.clone()], ..Broker::default() }).unwrap();
    let first = b(&r);
    ui.run(move || *broker::HANDLE.write() = seeded_source(first.clone()));
    ui.click("tab-requests");
    mark(&mut ui, "cancel:a1");
    r.pct = 0.6;
    let later = b(&r);
    ui.run(move || *broker::HANDLE.write() = seeded_source(later.clone()));
    assert!(ui.text("css=.main").contains("60%"));
    assert!(marked(&mut ui, "cancel:a1"));
}

/// Body runs and hole rewrites of every component named `name`.
fn cost(tree: &[aio::testing::MountedComponent], name: &str) -> u32 {
    tree.iter().map(|c| if c.name == name { c.renders + c.updates } else { 0 } + cost(&c.children, name)).sum()
}

#[test]
fn a_request_change_costs_the_readers_of_requests_alone() {
    let mut r = req("a1", "app-a", Status::Active, "");
    (r.end, r.pct) = (0, 0.2);
    let b = |r: &Req| to_value(Broker { reqs: vec![r.clone()], ..Broker::default() }).unwrap();
    let first = b(&r);
    let mut ui = mount(seed_pool(), Broker::default(), Remote::default());
    ui.run(move || *broker::HANDLE.write() = seeded_source(first.clone()));
    ui.click("tab-tasks");
    let before = ui.components();
    r.pct = 0.6;
    let later = b(&r);
    ui.run(move || *broker::HANDLE.write() = seeded_source(later.clone()));
    let after = ui.components();
    for name in ["Tasks", "TaskBlock", "ModelRow", "Page", "Group"] {
        assert_eq!(cost(&after, name), cost(&before, name), "{name} reads no request");
    }
    assert!(cost(&before, "TaskBlock") > 0, "the tab's blocks are there");
}

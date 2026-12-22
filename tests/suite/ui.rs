//! The panel, headless (aio's tests/ui.test.tsx): each tab from a seeded state,
//! the tabs' navigation, and that each action calls its cell's method: its
//! answer shows as the cell's new state, or as the method's refusal.
//! Each test holds the process (`exclusive`): aipro's home is shared with tests that clear it.
use std::collections::BTreeMap;
use std::sync::Arc;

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
        step: None,
        steps: None,
        mode: None,
        mode_detail: None,
        prefill: None,
    }
}

/// The panel on these cells' states.
fn mount(p: Pool, b: Broker, r: Remote) -> TestUi {
    crate::sandbox();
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

/// The calls since the last look were taken.
#[track_caller]
fn took(ui: &mut TestUi) {
    assert_eq!(ui.failures(), Vec::<String>::new());
}

#[track_caller]
fn refused(ui: &mut TestUi, why: &str) {
    assert_eq!(ui.failures(), [why]);
}

fn pool_now(ui: &mut TestUi) -> Arc<Pool> {
    ui.run(|| pool::HANDLE.read().state())
}

fn broker_now(ui: &mut TestUi) -> Arc<Broker> {
    ui.run(|| broker::HANDLE.read().state())
}

fn remote_now(ui: &mut TestUi) -> Arc<Remote> {
    ui.run(|| remote::HANDLE.read().state())
}

#[test]
fn overview_then_tasks_use_a_model_and_back_to_auto() {
    let _x = aio::testing::exclusive();
    let mut ui = panel(seed_pool());
    ui.until_contains("css=.rail", "VRAM · all GPUs");
    assert!(ui.present("load"), "load chart behind the numbers");
    assert_eq!(ui.text("css=.main h1"), "Overview");
    ui.click("tab-tasks");
    ui.until_contains("css=.main", "Translate");
    ui.click("more:text.translate"); // past the best three
    ui.click("use:text.translate:ollama/big:30b");
    took(&mut ui);
    assert_eq!(pool_now(&mut ui).preferred.get(&TaskId::TextTranslate).map(String::as_str), Some("ollama/big:30b"));

    let mut p = seed_pool();
    p.preferred = BTreeMap::from([(TaskId::TextTranslate, "ollama/big:30b".to_string())]);
    let mut ui = panel(p);
    ui.click("tab-tasks");
    ui.click("auto:text.translate");
    took(&mut ui);
    assert!(pool_now(&mut ui).preferred.is_empty());
}

#[test]
fn tasks_fold_cloud_and_on_disk_models_behind_one_row() {
    let _x = aio::testing::exclusive();
    let mut ui = panel(seed_pool());
    ui.click("tab-tasks");
    assert!(ui.text("css=.main .pg-sub").ends_with("tasks can run on this machine. Apps ask for a task or a model."));
    assert_eq!(ui.text("more:text.chat"), "1 more local · 1 cloud", "the best three show");
    assert!(ui.absent("css=[data-t='use:text.chat:ollama/giant:cloud']"), "folded");
    ui.click("more:text.chat");
    assert_eq!(ui.text("more:text.chat"), "Show less");
    assert!(ui.present("use:text.chat:ollama/giant:cloud"));
}

#[test]
fn default_models_choose_one_per_task_then_back_to_recommended() {
    let _x = aio::testing::exclusive();
    let mut ui = panel(seed_pool());
    ui.click("tab-default models");
    ui.until_contains("css=.main", "Recommended — ");
    assert_eq!(ui.value("default:text.translate"), "");
    ui.select("default:text.translate", "ollama/mid:8b");
    took(&mut ui);
    assert_eq!(pool_now(&mut ui).preferred.get(&TaskId::TextTranslate).map(String::as_str), Some("ollama/mid:8b"));

    let mut p = seed_pool();
    p.preferred = BTreeMap::from([(TaskId::TextTranslate, "ollama/mid:8b".to_string())]);
    let mut ui = panel(p);
    ui.click("tab-default models");
    ui.until_contains("css=.main", "your choice");
    assert_eq!(ui.value("default:text.translate"), "ollama/mid:8b");
    ui.click("reset:text.translate");
    took(&mut ui);
    assert!(pool_now(&mut ui).preferred.is_empty());
}

#[test]
fn requests_list_refusals_and_the_filter_shows_only_them() {
    let _x = aio::testing::exclusive();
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
    let _x = aio::testing::exclusive();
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
    took(&mut ui);
    ui.click("later:q2");
    took(&mut ui);
    let boosts: Vec<_> = broker_now(&mut ui).reqs.iter().map(|r| r.boost).collect();
    assert_eq!(boosts, [Some(1), Some(-1)], "q1 to the front, q2 behind it");
    assert_eq!(ui.attr("cancel:q1", "aria-label").as_deref(), Some("Drop"));
    ui.click("cancel:q1");
    took(&mut ui);
    assert!(broker_now(&mut ui).cancelling.contains("q1"), "it leaves at its next look");
    ui.click("clear-done");
    took(&mut ui);
    assert_eq!(broker_now(&mut ui).reqs.len(), 2, "live requests stay");
}

#[test]
fn settings_gpu_reserve_defaults_to_4_gb_on_a_display_gpu() {
    let _x = aio::testing::exclusive();
    let mut ui = panel(seed_pool());
    ui.click("tab-settings");
    ui.until_contains("css=.main", "GPU memory kept free");
    assert_eq!(ui.value("reserve:nvidia:0"), "4");
    ui.select("reserve:nvidia:0", "8");
    took(&mut ui);
    assert_eq!(pool_now(&mut ui).reserves.get("nvidia:0"), Some(&(8 * aipro_runners::hw::GB)));
    assert_eq!(ui.value("max-wait"), "86400000", "a day by default");
    ui.select("max-wait", "3600000");
    took(&mut ui);
    assert_eq!(broker_now(&mut ui).max_wait_ms, 3_600_000);
}

#[test]
fn the_right_bar_shows_speeds_and_each_gpus_memory_on_every_tab() {
    let _x = aio::testing::exclusive();
    let mut running = req("r1", "opencode", Status::Active, "");
    (running.task, running.phase, running.rate, running.unit) =
        (Some(Task::Id(TaskId::TextCode)), "generate".into(), 42.4, "tok/s".into());
    let mut done = req("r0", "opencode", Status::Done, "");
    done.prefill = Some(3000.0);
    let mut older = req("r-1", "opencode", Status::Done, "");
    older.prefill = Some(1000.0);
    let b = Broker { reqs: vec![older, done, running], ..Broker::default() };
    let mut ui = mount(seed_pool(), b, Remote::default());
    for tab in ["tab-overview", "tab-settings"] {
        ui.click(tab);
        ui.until_contains("rail-gen-rate", "42 tok/s");
        assert_eq!(ui.text("rail-prefill"), "3000 tok/s · avg 2000");
        assert!(ui.text("rail-cpu").contains("5%"));
        assert!(ui.text("rail-gpu-0").contains("Desktop & display"), "{}", ui.text("rail-gpu-0"));
        assert!(ui.text("rail-gpu-0").contains("🖥️"), "the monitor's GPU says so");
    }
}

#[test]
fn activity_merges_model_events_and_finished_requests_and_clears() {
    let _x = aio::testing::exclusive();
    let mut p = seed_pool();
    let ev = |at, text: &str| aipro_pick::events::Ev {
        at,
        model: "llama/m".into(),
        kind: aipro_pick::events::EvKind::Loaded,
        text: text.into(),
    };
    p.events = vec![ev(epoch_ms() - 5_000, "loaded on GPU 0")];
    let b = Broker { reqs: vec![req("r1", "opencode", Status::Done, "")], ..Broker::default() };
    let mut ui = mount(p, b, Remote::default());
    ui.until_contains("css=.main", "loaded on GPU 0");
    assert!(shows(&mut ui, "opencode"), "a finished request in Activity");
    assert!(!ui.text("css=.main").contains("Latest"), "one list, not two");
    ui.click("clear-activity");
    took(&mut ui);
    ui.until_contains("css=.main", "Nothing yet");
    assert!(pool_now(&mut ui).events.is_empty() && pool_now(&mut ui).cleared > 0);
}

#[test]
fn every_tab_renders() {
    let _x = aio::testing::exclusive();
    let mut ui = panel(seed_pool());
    for (tab, title, text) in [
        ("tab-overview", "Overview", "Activity"),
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
fn hardware_says_models_load_on_a_card_without_a_monitor() {
    let _x = aio::testing::exclusive();
    let mut p = seed_pool();
    let mut second = p.hw.gpus[0].clone();
    second.id = "nvidia:1".into();
    second.display = false;
    p.hw.gpus.push(second);
    let mut ui = panel(p);
    ui.click("tab-hardware");
    ui.until_contains("css=.main", "models load on a card without a monitor first");
    // one card: nothing to choose, no hint
    let mut ui = panel(seed_pool());
    ui.click("tab-hardware");
    ui.until_contains("css=.main", "nvidia:0");
    assert!(!ui.text("css=.main").contains("without a monitor first"));
    // two cards, both driving a monitor: no card is the free one, so no hint either
    let mut both = seed_pool();
    let mut second = both.hw.gpus[0].clone();
    second.id = "nvidia:1".into();
    both.hw.gpus.push(second);
    let mut ui = panel(both);
    ui.click("tab-hardware");
    ui.until_contains("css=.main", "nvidia:1");
    assert!(!ui.text("css=.main").contains("without a monitor first"));
}

#[test]
fn apps_reorder_pause_and_solo_call_the_broker() {
    let _x = aio::testing::exclusive();
    let now = epoch_ms();
    let b = Broker { apps: BTreeMap::from([app("app-a", 1, now), app("app-b", 2, now)]), ..Broker::default() };
    let mut ui = mount(seed_pool(), b, Remote::default());
    ui.click("tab-apps");
    ui.until_contains("css=.main", "app-b");
    assert!(ui.disabled("up:app-a"), "the first can't go higher");
    assert!(ui.disabled("down:app-b"), "the last can't go lower");
    ui.click("up:app-b");
    took(&mut ui);
    ui.click("pause:app-a");
    took(&mut ui);
    ui.click("solo:app-b");
    took(&mut ui);
    let p = broker_now(&mut ui).policy.clone();
    assert_eq!(
        (p.order, p.paused, p.solo),
        (vec!["app-b".into(), "app-a".into()], vec!["app-a".into()], Some("app-b".into()))
    );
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
    took(&mut ui);
    ui.click("forget:app-a");
    took(&mut ui);
    let b = broker_now(&mut ui);
    assert_eq!((b.policy.solo.clone(), b.apps.keys().cloned().collect::<Vec<_>>()), (None, vec!["app-b".to_string()]));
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
    let _x = aio::testing::exclusive();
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
    assert!(shows(&mut ui, "ggml-large-v3-turbo · whisper.cpp") && shows(&mut ui, "kokoro · speech"), "by label");
    ui.click("tab-models");
    ui.click("models-loaded");
    ui.until_contains("css=.main", "held · app-v");
}

#[test]
fn models_downloads_listed_apart_with_progress_and_cancel_own_models_deletable() {
    let _x = aio::testing::exclusive();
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
    took(&mut ui);
    let said =
        || pool::HANDLE.read().state().error.as_deref().is_some_and(|e| e.starts_with("delete llama/mine-1b: /x: "));
    ui.until("its path's error shown", said);
    ui.click("models-get");
    ui.until_contains("css=.main", "40%");
    assert!(ui.present("cancel:llama/get-1b"));
    assert!(ui.absent("delete:llama/mine-1b"), "on-disk models stay off Download");
    ui.click("cancel:llama/get-1b");
    took(&mut ui);
    ui.click("models-all");
    ui.click("load:ollama/small:2b");
    took(&mut ui);
}

#[test]
fn engines_start_stop_and_show_their_log() {
    let _x = aio::testing::exclusive();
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
    // Engines no machine has: a test starts nothing.
    p.engines = vec![engine("alpha", EngineState::Stopped), engine("beta", EngineState::Ready)];
    let mut ui = panel(p);
    ui.click("tab-engines");
    ui.click("start:alpha");
    refused(&mut ui, "set_engine: unknown engine alpha");
    ui.click("stop:beta");
    refused(&mut ui, "set_engine: unknown engine beta");
    assert!(ui.absent("text=no output yet"));
    ui.click("LogAlphaButton");
    assert!(ui.present("text=no output yet"));
    assert_eq!(ui.text("css=.main .row:has(.disc.open) b"), "ALPHA");
}

#[test]
fn settings_apps_on_other_machines_address_keys_revoke() {
    let _x = aio::testing::exclusive();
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
    took(&mut ui);
    assert!(ui.disabled("remote-add"), "a name first");
    ui.type_text("remote-name", "isay@desk");
    ui.click("remote-add");
    took(&mut ui);
    assert!(ui.present("remote-hide-key"), "the key, shown once");
    // Kept by its hash once the file is written; the revoked one gone.
    let kept = || remote::HANDLE.read().state().apps.iter().map(|a| a.app.clone()).collect::<Vec<_>>() == ["isay@desk"];
    ui.until("the new key kept", kept);
    ui.uncheck("remote-allow");
    took(&mut ui);
    ui.set_value("remote-port", "7850");
    ui.blur("remote-port");
    took(&mut ui);
    let r = remote_now(&mut ui);
    assert_eq!((r.allowed, r.port), (false, 7850));
    _ = std::fs::remove_dir_all(aipro_io::paths::home());
}

#[test]
fn the_sidebar_and_overview_say_what_runs() {
    let _x = aio::testing::exclusive();
    let mut p = seed_pool();
    p.models[1].loaded = true;
    let mut running = req("a1", "app-a", Status::Active, "");
    (running.model, running.end) = ("ollama/mid:8b".into(), 0);
    let b = Broker { reqs: vec![running, req("q1", "app-b", Status::Queued, "")], ..Broker::default() };
    let mut ui = mount(p, b, Remote::default());
    assert_eq!(ui.text("side-now"), "1 running on video.generate · 1 queued", "a model by its task");
    assert_eq!(ui.text("tab-models"), "Models1", "one loaded");
    assert!(!ui.text("css=.side-foot").contains("VRAM"), "memory is the right bar's");
    // a request whose model still loads says Loading, in orange
    let mut loading = req("l1", "app-c", Status::Active, "");
    (loading.model, loading.end, loading.phase) = ("ollama/mid:8b".into(), 0, "load".into());
    let ui2 = mount(seed_pool(), Broker { reqs: vec![loading], ..Broker::default() }, Remote::default());
    assert!(ui2.text("css=.activity").contains("Loading"));
    assert!(ui2.present("css=.activity .pill.orange"));
    assert!(ui2.absent("css=.activity [role=progressbar]"), "no progress bar in Activity");
    assert!(ui2.absent("css=.activity .ell.warn-t, .activity .ev .ell.dim"), "messages are never cut");
    assert!(!ui2.text("css=.activity").contains("mid:8b"), "no model name in Activity");
    assert_eq!(ui2.text("css=.activity [data-t=req-task]"), "video.generate", "the task's id");
    assert!(ui2.present("css=.activity .tag.task-video"), "in its group's colour");
    let tip = ui2.attr("css=.activity [data-t=req-task]", "title").unwrap_or_default();
    assert!(tip.ends_with("mid:8b · Ollama"), "its model on hover, by label: {tip}");
    // Activity: running and queued on top, then what closed; the filter picks a part
    assert_eq!(ui.text("active-n"), "2 active");
    assert!(ui.text("css=.activity").contains("app-b"), "the queued one is in Activity");
    ui.click("show-closed");
    assert!(!ui.text("css=.activity").contains("app-b"), "closed: no queued request");
    ui.click("show-active");
    assert!(ui.text("css=.activity").contains("app-b"));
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
    let _x = aio::testing::exclusive();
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
    let _x = aio::testing::exclusive();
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

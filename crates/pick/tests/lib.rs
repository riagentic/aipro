//! aipro's tests/lib.test.ts (models, pick, defaults, taskdef, glow, events), the pick/tierOf/cantRun
//! parts of tests/media.test.ts, rank of tests/engine.test.ts and modeAlert of tests/llama-plan.test.ts.

mod common;

use std::collections::BTreeMap;

use aipro_contract::{Cap, DeclineKind, Input, Mode, Need, Quality, Req, Status, TASKS, Task, TaskId, Why};
use aipro_media::catalog::{CATALOG, Engine};
use aipro_media::media::MEDIA;
use aipro_pick::acquire::cant_run;
use aipro_pick::defaults::{RECOMMENDED, TIERED, defaults};
use aipro_pick::events::{Ev, EvKind, KEEP_EVENTS, logged, mode_alert, model_events};
use aipro_pick::glow::{FPS, FRAMES, Glow, glow_change, glow_of};
use aipro_pick::models::{FileSize, Model, Phase, RuntimeId, group_gguf, parse_ollama, tasks_of};
use aipro_pick::pick::{Ctx, billions, pick, rank, tier_of};
use aipro_pick::taskdef::{def_of, task_def, task_id};
use aipro_runners::hw::GB as GIB;
use common::*;
use serde_json::json;

use Quality::{Best, Low, Normal};

#[test]
fn tasks_of_general_tasks_from_capabilities_then_the_name() {
    assert_eq!(tasks_of("x", &["embedding"]), vec![]); // no task uses embeddings
    assert_eq!(tasks_of("whisper-large-v3", &[]), vec![Cap::Transcribe]);
    assert_eq!(tasks_of("kokoro-82m", &[]), vec![Cap::Speech]);
    assert_eq!(tasks_of("qwen-image-2.1-Q4", &[]), vec![Cap::Image]);
    assert_eq!(tasks_of("acestep-v15-turbo", &[]), vec![Cap::Music]);
    assert_eq!(tasks_of("qwen3:8b", &[]), vec![Cap::Text, Cap::Translate, Cap::Classify]);
    assert!(tasks_of("gemma", &["completion", "vision"]).contains(&Cap::Vision));
}

#[test]
fn parse_ollama_loaded_vram_cloud_is_remote_only_servable_tasks() {
    let ms = parse_ollama(
        &json!({ "models": [
            { "name": "a:1b", "size": 10, "capabilities": ["completion"] },
            { "name": "b:cloud", "size": 1 },
            { "name": "flux:dev" },
        ] }),
        &json!({ "models": [{ "name": "a:1b", "size_vram": 99 }] }),
    );
    let rows: Vec<_> = ms.iter().map(|m| (m.id.as_str(), m.loaded, m.vram_b, m.paid)).collect();
    assert_eq!(
        rows,
        [("ollama/a:1b", true, 99, false), ("ollama/b:cloud", false, 0, true), ("ollama/flux:dev", false, 0, false)]
    );
    assert_eq!(ms[2].tasks, vec![], "Ollama can't generate images — no task");
    assert_eq!(parse_ollama(&json!(null), &json!(null)), vec![]);
}

#[test]
fn group_gguf_shards_merge_adapters_attach_drafts_skip() {
    let f = |path: &str, size_b| FileSize { path: path.into(), size_b };
    let part = [f("/m/x-00001-of-00002.gguf", 3), f("/m/z.gguf", 1)];
    assert_eq!(group_gguf(&part).iter().map(|g| g.name.as_str()).collect::<Vec<_>>(), ["z"], "a shard short: not yet");
    let gs = group_gguf(&[
        f("/m/x-00002-of-00002.gguf", 4),
        f("/m/x-00001-of-00002.gguf", 3),
        f("/m/mmproj-x-F16.gguf", 1),
        f("/m/mtp-x.gguf", 1),
        f("/m/dflash-x-Q4_K_M.gguf", 1),
        f("/n/y-Q4_K_M.gguf", 2),
        f("/m/notes.txt", 1),
    ]);
    let rows: Vec<_> = gs
        .iter()
        .map(|g| (g.name.as_str(), g.path.as_str(), g.size_b, g.mmproj.as_deref(), g.draft.as_deref()))
        .collect();
    assert_eq!(
        rows,
        [
            ("x", "/m/x-00001-of-00002.gguf", 7, Some("/m/mmproj-x-F16.gguf"), Some("/m/dflash-x-Q4_K_M.gguf")),
            ("y-Q4_K_M", "/n/y-Q4_K_M.gguf", 2, None, None),
        ]
    );
}

#[test]
fn tier_of_quality_from_size_and_class() {
    assert_eq!(billions("qwen3:1.7b"), 1.7);
    assert_eq!(billions("Qwen3.8-27B-UD-Q4"), 27.0);
    assert_eq!(billions("11.9B"), 11.9);
    assert_eq!(billions("kimi-k2:1T"), 1000.0);
    let ms = models();
    let tiers: Vec<_> = ms.iter().filter(|m| !m.tasks.is_empty()).map(|m| tier_of(m, Task::Cap(m.tasks[0]))).collect();
    assert_eq!(tiers, [Low, Normal, Best, Normal, Best]);
    assert_eq!(tier_of(&model("acestep-v15-xl-turbo", 20.0), Task::Cap(Cap::Music)), Best);
}

fn with_loaded(name: &str) -> Vec<Model> {
    models().into_iter().map(|m| if m.name == name { Model { loaded: true, ..m } } else { m }).collect()
}

#[test]
fn pick_quality_is_a_minimum_the_cheapest_model_that_reaches_it() {
    let ms = models();
    let c = ctx(&ms);
    assert_eq!(got(&pick(&at(cap(Cap::Translate), Low), &c)), "ollama/small:2b (quality)");
    assert_eq!(got(&pick(&cap(Cap::Translate), &c)), "ollama/mid:8b (quality)");
    assert_eq!(got(&pick(&at(cap(Cap::Translate), Best), &c)), "ollama/big:30b (quality)");
    let big = with_loaded("big:30b");
    assert_eq!(got(&pick(&cap(Cap::Translate), &ctx(&big))), "ollama/big:30b (shared)");
    let small = with_loaded("small:2b");
    assert_eq!(got(&pick(&cap(Cap::Translate), &ctx(&small))), "ollama/mid:8b (quality)", "low can't serve normal");
    let pinned = Ctx { preferred: BTreeMap::from([(TaskId::TextChat, "ollama/big:30b".into())]), ..ctx(&ms) };
    assert_eq!(got(&pick(&cap(Cap::Text), &pinned)), "ollama/big:30b (pinned)");
}

#[test]
fn pick_asks_above_what_the_machine_has_best_available_said_so() {
    let ms = [model("small:2b", 2.0)];
    let p = pick(&at(cap(Cap::Text), Best), &ctx(&ms));
    assert_eq!(got(&p), "ollama/small:2b (quality)");
    assert_eq!(p.unwrap().note, "asked best; the best here is low");
}

fn llama(name: &str, size_gb: f64) -> Model {
    Model { id: format!("llama/{name}"), runtime: RuntimeId::Llama, ..model(name, size_gb) }
}

#[test]
fn pick_the_quality_profiles_for_coding_and_reasoning() {
    let ms = [
        llama("Hy-MT2-30B-A3B-Q4_K_M", 18.0),
        llama("Qwen3.8-27B-UD-Q4_K_XL", 18.0),
        llama("Qwen3.8-27B-UD-Q8_K_XL", 31.0),
        llama("Qwen3.8-Flash-Next-UD-Q4_K_XL", 111.0),
        llama("Swift-Qwen4-35B-A3B-Uncensored-Heretic-FITQ-4.00bpw", 21.5),
        llama("Muse-Glimmer-1.5-30B-UD-Q4_K_XL", 17.6),
    ];
    let c = Ctx {
        vram_total_b: b(48.0),
        vram_free_b: b(40.0),
        ram_free_b: b(128.0),
        preferred: defaults(&BTreeMap::new()),
        ..ctx(&ms)
    };
    // low: Hy-MT2 · normal: Muse Glimmer 1.5 · best: Flash-Next
    assert_eq!(got(&pick(&at(task(TaskId::TextCode), Low), &c)), "llama/Hy-MT2-30B-A3B-Q4_K_M (quality)");
    assert_eq!(got(&pick(&task(TaskId::TextCode), &c)), "llama/Muse-Glimmer-1.5-30B-UD-Q4_K_XL (pinned)");
    assert_eq!(got(&pick(&at(task(TaskId::TextCode), Best), &c)), "llama/Qwen3.8-Flash-Next-UD-Q4_K_XL (quality)");
    assert_eq!(got(&pick(&task(TaskId::TextReason), &c)), "llama/Muse-Glimmer-1.5-30B-UD-Q4_K_XL (pinned)");
    assert_eq!(got(&pick(&task(TaskId::TextChat), &c)), "llama/Muse-Glimmer-1.5-30B-UD-Q4_K_XL (pinned)");
    assert_eq!(got(&pick(&at(task(TaskId::TextReason), Best), &c)), "llama/Qwen3.8-Flash-Next-UD-Q4_K_XL (quality)");
    // above: Basalt's pack not here, its GGUF stands in; listed (Basalt runs), the pack is the default
    let mut with_pack = ms.to_vec();
    with_pack
        .push(Model { id: "basalt/Muse-Glimmer-1.5-30B-NVFP4".into(), ..llama("Muse-Glimmer-1.5-30B-NVFP4", 19.0) });
    let c = Ctx { preferred: defaults(&BTreeMap::new()), ..ctx(&with_pack) };
    for t in [TaskId::TextCode, TaskId::TextReason, TaskId::TextChat] {
        assert_eq!(got(&pick(&task(t), &c)), "basalt/Muse-Glimmer-1.5-30B-NVFP4 (pinned)", "{t:?}");
    }
    // the user's own choice replaces every profile
    let mine = Ctx {
        preferred: defaults(&BTreeMap::from([(TaskId::TextCode, "llama/Qwen3.8-27B-UD-Q8_K_XL".into())])),
        ..c.clone()
    };
    assert_eq!(got(&pick(&at(task(TaskId::TextCode), Low), &mine)), "llama/Qwen3.8-27B-UD-Q8_K_XL (pinned)");
}

#[test]
fn tier_of_a_profiles_model_is_that_quality_for_its_task() {
    let code = Task::Id(TaskId::TextCode);
    assert_eq!(tier_of(&llama("Hy-MT2-30B-A3B-Q4_K_M", 18.0), code), Low);
    assert_eq!(tier_of(&llama("Qwen3.8-Flash-Next-UD-Q4_K_XL", 111.0), code), Best);
    // the profile names it only for coding/reasoning
    assert_eq!(tier_of(&llama("Qwen3.8-Flash-Next-UD-Q4_K_XL", 111.0), Task::Id(TaskId::TextChat)), Normal);
}

fn named(model: &str) -> Need {
    Need { model: Some(model.into()), ..Need::default() }
}

#[test]
fn pick_by_model_preferred_with_fallback_or_strict() {
    let ms = models();
    let c = ctx(&ms);
    assert_eq!(got(&pick(&named("big:30b"), &c)), "ollama/big:30b (asked)");
    let fb = pick(&Need { task: Some(Task::Cap(Cap::Translate)), ..named("nope") }, &c);
    assert_eq!(got(&fb), "ollama/mid:8b (fallback)");
    assert!(fb.unwrap().note.contains("unknown model"));
    let strict = Need { task: Some(Task::Cap(Cap::Translate)), strict: Some(true), ..named("nope") };
    assert!(got(&pick(&strict, &c)).starts_with("unsupported"));
    let wrong = Need { task: Some(Task::Cap(Cap::Text)), ..named("nomic-embed-text") };
    assert!(got(&pick(&wrong, &c)).contains("mid:8b"), "wrong-task model falls back");
    assert!(got(&pick(&named("giant:cloud"), &c)).contains("paid: true"));
    let paid = Need { paid: Some(true), ..named("giant:cloud") };
    assert_eq!(got(&pick(&paid, &c)), "ollama/giant:cloud (asked)");
}

#[test]
fn pick_local_by_default_paid_only_when_the_app_asks() {
    let ms = models();
    let c = Ctx { preferred: BTreeMap::from([(TaskId::TextChat, "ollama/giant:cloud".into())]), ..ctx(&ms) };
    assert_eq!(got(&pick(&cap(Cap::Text), &c)), "ollama/mid:8b (quality)");
    let paid = Need { paid: Some(true), ..cap(Cap::Text) };
    assert_eq!(got(&pick(&paid, &c)), "ollama/giant:cloud (pinned)");
}

#[test]
fn pick_three_answers_unsupported_busy_ok() {
    let ms = models();
    assert!(got(&pick(&cap(Cap::Video), &ctx(&ms))).starts_with("unsupported"));
    let huge = [model("huge", 200.0)];
    assert!(got(&pick(&named("ollama/huge"), &ctx(&huge))).contains("more memory"));
    let busy = Ctx { busy: BTreeMap::from([("ollama/mid:8b".into(), 2)]), ..ctx(&ms) };
    let d = pick(&cap(Cap::Text), &busy).unwrap_err();
    assert_eq!((d.kind, d.can_queue), (DeclineKind::Busy, Some(true)));
    let tight = Ctx { vram_free_b: 0, ram_free_b: b(4.0), ..ctx(&ms) };
    assert_eq!(pick(&at(cap(Cap::Text), Best), &tight).unwrap_err().kind, DeclineKind::Busy);
}

#[test]
fn by_quality_below_the_asked_tier_a_model_on_disk_beats_a_smaller_download() {
    let disk = Model { tasks: vec![Cap::Speech], ..model("piper-cs-a", 0.0635) };
    let dl = Model { tasks: vec![Cap::Speech], download_b: Some(63_000_000), ..model("piper-cs-b", 0.0632) };
    let ms = [dl, disk.clone()];
    assert_eq!(pick(&cap(Cap::Speech), &ctx(&ms)).unwrap().model.id, disk.id);
}

#[test]
fn defaults_the_users_choice_over_the_recommended_one() {
    let (t, id) = RECOMMENDED[0];
    assert_eq!(defaults(&BTreeMap::new())[&t], id);
    assert_eq!(defaults(&BTreeMap::from([(t, "mine".into())]))[&t], "mine");
}

#[test]
fn pick_the_default_model_serves_its_task_missing_aipro_picks() {
    let ms = models();
    let c = Ctx {
        vram_total_b: 24 * GIB,
        vram_free_b: 24 * GIB,
        ram_free_b: 0,
        preferred: defaults(&BTreeMap::from([(TaskId::TextTranslate, "ollama/mid:8b".into())])),
        max_parallel: 4,
        ..ctx(&ms)
    };
    let p = pick(&cap(Cap::Translate), &c).unwrap();
    assert!(p.model.id == "ollama/mid:8b" && p.why == Why::Pinned);
    let gone = Ctx { preferred: BTreeMap::from([(TaskId::TextTranslate, "llama/not-here".into())]), ..c };
    assert_ne!(pick(&cap(Cap::Translate), &gone).unwrap().model.id, "llama/not-here");
}

#[test]
fn tasks_an_id_narrows_its_kind_an_older_name_serves_as_before() {
    let media = |name: &str, c: Cap| Model { runtime: RuntimeId::Media, tasks: vec![c], ..model(name, 20.0) };
    let ms = [
        Model { by_name: Some(true), audio_driven: Some(true), ..media("echo", Cap::Video) },
        media("wan", Cap::Video),
        Model { edits: Some(true), ..media("qimg", Cap::Image) },
        media("zimg", Cap::Image),
    ];
    let c = Ctx { models: &ms, ..ctx(&ms) };
    let one = |t: Task| match pick(&Need { task: Some(t), ..Need::default() }, &c) {
        Ok(p) => p.model.name.clone(),
        Err(d) => d.kind.as_str().into(),
    };
    assert_eq!(one(Task::Id(TaskId::VideoTalk)), "echo"); // its own task reaches a by-name model
    assert_eq!(one(Task::Id(TaskId::VideoGenerate)), "wan"); // lip-sync never serves plain video
    assert_eq!(one(Task::Cap(Cap::Video)), "wan"); // the older name: as before
    assert_eq!(one(Task::Id(TaskId::ImageEdit)), "qimg");
    assert_eq!(task_id(Task::Cap(Cap::Translate)), TaskId::TextTranslate);
    assert_eq!(def_of(Task::Id(TaskId::TextCode)).cap, Cap::Text);
    let talk = task_def(TaskId::VideoTalk).input.unwrap();
    let input = Input { image: Some("f.png".into()), ..Input::default() };
    assert_eq!(talk(&input).as_deref(), Some("\"video.talk\" takes { image, audio, prompt? }"));
    assert_eq!(talk(&Input { image: Some("f".into()), audio: Some("a".into()), ..Input::default() }), None);
}

#[test]
fn pick_an_unknown_size_sorts_last_best_vision_is_the_measured_best() {
    let v = |name: &str, gb: f64| Model { tasks: vec![Cap::Text, Cap::Vision], ..model(name, gb) };
    let g4 = Model { id: "llama/gemma-4-26B-A4B-it-UD-Q8_K_XL".into(), ..v("gemma-4-26B-A4B-it-UD-Q8_K_XL", 27.0) };
    let ms = [
        Model { id: "lmstudio/qwen3.8-27b@q4_k_xl".into(), ..v("qwen3.8-27b@q4_k_xl", 0.0) },
        v("Qwen3.8-27B-UD-Q4_K_XL", 17.0),
        g4.clone(),
    ];
    let c = Ctx { vram_total_b: b(48.0), vram_free_b: b(46.0), ..ctx(&ms) };
    assert_eq!(got(&pick(&at(task(TaskId::TextCode), Best), &c)), "ollama/Qwen3.8-27B-UD-Q4_K_XL (quality)");
    assert_eq!(got(&pick(&at(task(TaskId::VisionRead), Best), &c)), format!("{} (quality)", g4.id));
}

fn req(status: Status, note: &str) -> Req {
    serde_json::from_value(json!({ "id": "r", "app": "a", "task": null, "model": "m", "status": status,
        "pct": 0, "phase": "", "note": note, "rate": 0, "avg": 0, "unit": "", "at": 0, "end": 0 }))
    .unwrap()
}

#[test]
fn glow_frames_while_work_runs_the_tooltip_says_what_runs_waits_and_is_loaded() {
    let m = |name: &str| Model { id: format!("llama/{name}"), ..Model::new(name, RuntimeId::Llama, true) };
    let ms = [
        Model { loaded: true, mode: Some(Mode::Vram), ..m("Hy-MT2-30B-A3B-Q4_K_M") },
        Model { phase: Some(Phase::Loading), ..m("Qwen3.8-27B-UD-Q4_K_XL") },
        m("gemma-3-12b-it-Q8_0"), // on disk only
    ];
    let idle = glow_of(&[req(Status::Done, "")], &[]);
    let one = glow_of(&[req(Status::Active, ""), req(Status::Queued, ""), req(Status::Active, "making room")], &ms);
    let two = glow_of(&[req(Status::Active, ""), req(Status::Active, "")], &ms);
    assert_eq!(idle, Glow { on: false, tip: "aipro — idle".into() });
    assert_eq!(one.tip, "aipro — 1 running · 2 queued\nHy-MT2-30B-A3B · GPU\nQwen3.8-27B · loading");
    assert!(!glow_of(&[req(Status::Active, "making room")], &[]).on); // not work yet
    let off = glow_change(None, &idle).unwrap();
    assert_eq!(
        (off.window, off.tray, off.tooltip.as_deref(), off.fps),
        (Some(vec![]), Some(vec![]), Some("aipro — idle"), 10)
    );
    assert_eq!(glow_change(Some(&idle), &idle), None);
    let frames: Vec<String> = FRAMES.map(String::from).to_vec();
    let on = glow_change(Some(&idle), &one).unwrap();
    assert_eq!(
        (on.window, on.tray, on.tooltip, on.fps),
        (Some(frames.clone()), Some(frames), Some(one.tip.clone()), FPS)
    );
    let tip = glow_change(Some(&one), &two).unwrap();
    assert_eq!(tip.window, None); // frames keep going
    assert_eq!(tip.tooltip.unwrap().split('\n').next(), Some("aipro — 2 running · 0 queued"));
    assert_eq!(glow_change(Some(&two), &two), None);
    // Too many models for 127 characters: the rest counted.
    let many: Vec<Model> =
        (0..9).map(|i| Model { loaded: true, mode: Some(Mode::Hybrid), ..m(&format!("Model-number-{i}")) }).collect();
    let tip = glow_of(&[], &many).tip;
    assert!(tip.encode_utf16().count() <= 127, "{}", tip.len());
    let more = tip.rsplit('\n').next().and_then(|l| l.strip_prefix('+')?.strip_suffix(" more")?.parse::<usize>().ok());
    assert!(more.is_some(), "{tip}");
}

#[test]
fn events_loading_loaded_with_its_time_and_place_unloaded_with_why() {
    let m = Model::new("X", RuntimeId::Llama, true);
    let hybrid =
        Model { mode: Some(Mode::Hybrid), gpus: Some(vec!["nvidia:0".into()]), ram_b: Some(12 * GIB), ..m.clone() };
    let why = |id: &str| (id == "llama/X").then(|| "idle 12 min".to_string());
    let rows = |evs: Vec<Ev>| evs.into_iter().map(|e| (e.kind, e.text)).collect::<Vec<_>>();
    let loading = Model { phase: Some(Phase::Loading), since: Some(1_000), ..hybrid.clone() };
    assert_eq!(
        rows(model_events(&[], &[loading], why, 2_000)),
        [(EvKind::Loading, "GPU 0 · 12 GB in RAM · HYBRID".into())]
    );
    let was = Model { phase: Some(Phase::Loading), since: Some(1_000), ..m.clone() };
    let loaded = Model { loaded: true, ..hybrid };
    assert_eq!(
        rows(model_events(&[was], &[loaded], why, 4_000)),
        [(EvKind::Loaded, "GPU 0 · 12 GB in RAM · HYBRID · in 3.0 s".into())]
    );
    let on = Model { loaded: true, ..m.clone() };
    assert_eq!(
        rows(model_events(std::slice::from_ref(&on), &[m], why, 5_000)),
        [(EvKind::Unloaded, "idle 12 min".into())]
    );
    assert_eq!(model_events(std::slice::from_ref(&on), std::slice::from_ref(&on), why, 6_000), []);
    let many: Vec<Ev> =
        (0..50).map(|i| Ev { at: i, model: "M".into(), kind: EvKind::Loaded, text: String::new() }).collect();
    assert_eq!(logged(&[], &many).len(), KEEP_EVENTS);
    assert_eq!(logged(&[], &many)[0].at, 50 - KEEP_EVENTS as u64); // the oldest go
}

fn engine_str(e: Engine) -> String {
    serde_json::to_value(e).unwrap().as_str().unwrap().into()
}

#[test]
fn every_task_has_a_recommended_default_that_serves_it() {
    for &(t, id) in RECOMMENDED {
        assert!(TASKS.contains(&t));
        let (engine, name) = id.split_once('/').unwrap();
        let Some(e) = CATALOG.iter().find(|x| x.id == name) else { continue }; // adopted from another app
        assert_eq!(engine_str(e.engine), engine, "{t:?}");
        assert!(e.tasks.contains(&task_def(t).cap), "{t:?}: {id}");
    }
}

#[test]
fn every_profiles_model_is_a_catalog_model_that_serves_the_task() {
    for &(t, _, id) in TIERED {
        let (engine, name) = id.split_once('/').unwrap();
        let Some(e) = CATALOG.iter().find(|x| x.id == name) else { continue }; // adopted from another program
        assert_eq!(engine_str(e.engine), engine, "{t:?}");
        assert!(e.tasks.contains(&task_def(t).cap), "{t:?}: {id}");
    }
}

#[test]
fn data_forecast_a_series_of_at_least_3_numbers() {
    let input = task_def(TaskId::DataForecast).input.unwrap();
    let series = |s: Vec<f64>| Input { series: Some(s), ..Input::default() };
    assert_eq!(input(&series(vec![1.0, 2.0, 3.0])), None);
    assert!(input(&series(vec![1.0, 2.0])).unwrap().contains("series"));
    assert!(input(&series(vec![1.0, f64::NAN, 3.0])).unwrap().contains("series"));
    assert!(input(&Input::default()).unwrap().contains("series"));
}

#[test]
fn pick_a_machine_without_what_a_task_needs_says_why() {
    let img = Model {
        id: "media/flux-dev".into(),
        tasks: vec![Cap::Image],
        ready: false,
        not_ready: Some("needs an NVIDIA GPU (CUDA) — none here".into()),
        ..model("flux-dev", 12.0)
    };
    let ms = [img];
    assert_eq!(
        got(&pick(&cap(Cap::Image), &ctx(&ms))),
        "unsupported: no model on this machine can do \"image\" — needs an NVIDIA GPU (CUDA) — none here"
    );
    let strict = Need { strict: Some(true), ..named("media/flux-dev") };
    assert_eq!(got(&pick(&strict, &ctx(&ms))), "unsupported: media/flux-dev: needs an NVIDIA GPU (CUDA) — none here");
}

// ── tests/media.test.ts ───────────────────────────────────────────────

fn media(name: &str, c: Cap) -> Model {
    Model {
        id: format!("media/{name}"),
        runtime: RuntimeId::Media,
        tasks: vec![c],
        need_b: Some(b(18.0)),
        ..model(name, 20.0)
    }
}
fn media_ctx(models: &[Model]) -> Ctx<'_> {
    Ctx { ram_free_b: b(100.0), ..ctx(models) }
}
fn entry(id: &str) -> &'static aipro_media::catalog::Entry {
    MEDIA.iter().find(|e| e.id == id).unwrap()
}

#[test]
fn an_engines_own_tier_beats_the_size_guess() {
    let m = Model { tier: Some(Best), params: "7B".into(), ..media("qwen-image-21", Cap::Image) };
    assert_eq!(tier_of(&m, Task::Cap(Cap::Image)), Best);
    assert_eq!(tier_of(&Model { tier: None, ..m }, Task::Cap(Cap::Image)), Normal);
    assert_eq!(entry("z-image-turbo").media.as_ref().unwrap().tier, Low); // Fastest
}

#[test]
fn a_picture_to_change_needs_a_model_that_edits() {
    let gen_ = Model { tier: Some(Normal), ..media("chroma1-hd", Cap::Image) };
    let edit = Model { tier: Some(Best), edits: Some(true), ..media("qwen-image-21", Cap::Image) };
    let ms = [gen_.clone(), edit.clone()];
    assert_eq!(pick(&cap(Cap::Image), &media_ctx(&ms)).unwrap().model.id, gen_.id);
    let edits = Need { edit: Some(true), ..cap(Cap::Image) };
    assert_eq!(pick(&edits, &media_ctx(&ms)).unwrap().model.id, edit.id);
    let only = [gen_];
    let none = pick(&edits, &media_ctx(&only)).unwrap_err();
    assert_eq!(none.kind, DeclineKind::Unsupported);
    assert!(none.reason.contains("changes a given image"));
    assert_eq!(entry("qwen-image-21").media.as_ref().unwrap().edits, Some(true));
}

#[test]
fn media_fit_is_the_gpu_memory_it_holds_not_the_download() {
    let z = entry("z-image-turbo"); // 32.7 GB on disk, 13 GB on the card
    assert_eq!(cant_run(z, z.size_b, b(24.0)), None);
    assert!(cant_run(z, z.size_b, b(10.0)).unwrap().contains("needs"));
}

#[test]
fn a_by_name_model_is_never_a_plain_tasks_pick_unless_pinned() {
    let z = Model { tier: Some(Low), ..media("z-image-turbo", Cap::Image) };
    let ck = Model {
        tier: Some(Best),
        by_name: Some(true),
        params: "1B".into(),
        ..media("ckpt:pony.safetensors", Cap::Image)
    };
    let ms = [z.clone(), ck.clone()];
    assert_eq!(pick(&at(cap(Cap::Image), Best), &media_ctx(&ms)).unwrap().model.id, z.id);
    let strict = Need { task: Some(Task::Cap(Cap::Image)), strict: Some(true), ..named(&ck.id) };
    assert_eq!(pick(&strict, &media_ctx(&ms)).unwrap().model.id, ck.id);
    let pinned = Ctx { preferred: BTreeMap::from([(TaskId::ImageGenerate, ck.id.clone())]), ..media_ctx(&ms) };
    assert_eq!(pick(&cap(Cap::Image), &pinned).unwrap().model.id, ck.id);
    let by_name = |id| entry(id).media.as_ref().unwrap().by_name;
    assert!(by_name("kroma") == Some(true) && by_name("echomimic-v3") == Some(true));
    assert_eq!(by_name("xtts-v2"), Some(true), "non-commercial: only for an app that asks for it");
    let tiers: Vec<_> =
        ["chatterbox-mtl", "xtts-v2", "mms-deu"].map(|id| entry(id).media.as_ref().unwrap().tier).into();
    assert_eq!(tiers, [Best, Normal, Low]);
}

/// Copying a voice in Czech: only XTTS can, and it is never picked by itself. The refusal names it.
#[test]
fn a_language_only_a_by_name_voice_speaks_is_refused_naming_it() {
    let speaks = |id, langs: &[&str]| Model {
        langs: Some(langs.iter().map(|l| l.to_string()).collect()),
        ..media(id, Cap::Speech)
    };
    let ms = [speaks("chatterbox-mtl", &["en"]), Model { by_name: Some(true), ..speaks("xtts-v2", &["en", "cs"]) }];
    let clone = |lang: &str| Need { lang: Some(lang.into()), ..task(TaskId::SpeechClone) };
    assert_eq!(pick(&clone("en"), &media_ctx(&ms)).unwrap().model.id, ms[0].id);
    let no = pick(&clone("cs"), &media_ctx(&ms)).unwrap_err().reason;
    assert!(no.ends_with(&format!("(have: en) — {} does, by name only", ms[1].id)), "{no}");
    let asked = Need { model: Some(ms[1].id.clone()), ..clone("cs") };
    assert_eq!(pick(&asked, &media_ctx(&ms)).unwrap().model.id, ms[1].id);
}

// ── tests/engine.test.ts ──────────────────────────────────────────────

#[test]
fn rank_a_model_on_disk_beats_one_that_must_download() {
    let disk = Model { tasks: vec![Cap::Translate], runtime: RuntimeId::Llama, ..model("disk-8b", 6.0) };
    let dl = Model { tasks: vec![Cap::Translate], download_b: Some(2_000_000_000), ..model("dl-2b", 2.0) };
    let ms = [dl.clone(), disk.clone()];
    let c = Ctx { vram_total_b: 24_000_000_000, vram_free_b: 24_000_000_000, ..ctx(&ms) };
    let ids: Vec<_> = rank(Task::Cap(Cap::Translate), &c, false).iter().map(|m| m.id.clone()).collect();
    assert_eq!(ids, [disk.id, dl.id]);
}

// ── tests/llama-plan.test.ts ──────────────────────────────────────────

#[test]
fn machines_hybrid_or_ram_alerts_only_for_a_model_that_fits_the_empty_gpus() {
    // the 27B hybrid: a problem on the big machine, normal on the laptop
    assert!(mode_alert(Some(Mode::Hybrid), Some(true)));
    assert!(!mode_alert(Some(Mode::Hybrid), Some(false)));
    assert!(!mode_alert(Some(Mode::Ram), Some(false))); // no GPU: RAM is normal
    assert!(!mode_alert(Some(Mode::Vram), Some(true)));
    assert!(mode_alert(Some(Mode::Hybrid), None)); // unknown: look
}

#[test]
fn a_model_is_named_by_its_file_and_engine_everywhere() {
    use aipro_pick::models::{RuntimeId, label_of};
    let mut m = Model::new("Muse-Glimmer-1.5-30B-NVFP4", RuntimeId::Llama, true);
    assert_eq!(m.label(), "Muse-Glimmer-1.5-30B-NVFP4 · llama.cpp");
    m.engine = Some("Basalt".into());
    assert_eq!(label_of(&m.id.clone(), &[m]), "Muse-Glimmer-1.5-30B-NVFP4 · Basalt");
    assert_eq!(label_of("llama/gone", &[]), "llama/gone");
    assert_eq!(Model::new("gemma4:12b", RuntimeId::Ollama, true).engine_name(), "Ollama");
}

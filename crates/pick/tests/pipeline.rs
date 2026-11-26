//! aipro's tests/pipeline.test.ts, and the pure part of tests/cells.test.ts's pipeline cases: each
//! stage picked as the broker picks it, the set checked and counted.

mod common;

use std::collections::BTreeSet;

use aipro_contract::{Cap, Lease, Need, Pipeline, Preset, Quality, Session, Task, TaskId, Why};
use aipro_pick::ctx::ctx_of;
use aipro_pick::models::{Model, RuntimeId, vram_need};
use aipro_pick::pick::{Picked, pick, served};
use aipro_pick::pipeline::{Stage, cant_fit, pinned_of, pipeline_needs, pipeline_ok, session_need_b, sessions_after};
use aipro_runners::hw::{Reserves, usable_of};
use common::{GB, b, hw, model, models};
use serde_json::json;

fn ears() -> Model {
    Model {
        id: "whisper/ggml-large-v3-turbo".into(),
        runtime: RuntimeId::Whisper,
        tasks: vec![Cap::Transcribe],
        need_b: Some(b(3.0)),
        ..model("ggml-large-v3-turbo", 1.5)
    }
}
fn mouth() -> Model {
    Model { need_b: Some(b(4.0)), ..model("small:2b", 2.0) }
}
fn voice() -> Model {
    // the voices run on the CPU
    Model {
        id: "speech/kokoro".into(),
        runtime: RuntimeId::Speech,
        tasks: vec![Cap::Speech],
        need_b: Some(0),
        ..model("kokoro", 0.3)
    }
}

fn stage(m: &Model) -> Stage<'_> {
    Stage {
        need: Need::default(),
        pick: Picked { model: m, task: Task::Id(TaskId::TextChat), why: Why::Quality, note: String::new() },
    }
}

fn need(t: TaskId, lang: Option<&str>, quality: Option<Quality>) -> Need {
    Need { task: Some(Task::Id(t)), lang: lang.map(Into::into), quality, ..Need::default() }
}

#[test]
fn pipeline_the_voice_preset_is_transcribe_chat_say() {
    let voice =
        |lang: Option<&str>, quality| Pipeline::Preset { preset: Preset::Voice, lang: lang.map(Into::into), quality };
    assert_eq!(
        pipeline_needs(&voice(None, None)),
        Ok(vec![
            need(TaskId::SpeechTranscribe, None, None),
            need(TaskId::TextChat, None, None),
            need(TaskId::SpeechSay, None, None)
        ])
    );
    // lang reaches the stages that speak; quality reaches all three.
    let best = Some(Quality::Best);
    assert_eq!(
        pipeline_needs(&voice(Some("cs"), best)),
        Ok(vec![
            need(TaskId::SpeechTranscribe, Some("cs"), best),
            need(TaskId::TextChat, None, best),
            need(TaskId::SpeechSay, Some("cs"), best),
        ])
    );
    // Your own stages come back in the order given.
    let needs = vec![need(TaskId::SpeechTranscribe, None, None), need(TaskId::SpeechClone, None, None)];
    assert_eq!(pipeline_needs(&Pipeline::Needs { needs: needs.clone() }), Ok(needs));
}

#[test]
fn pipeline_a_pipeline_with_no_valid_stage_is_refused_not_guessed() {
    assert_eq!(pipeline_needs(&Pipeline::Needs { needs: vec![] }), Err("needs: at least one need".into()));
    let strict = Need { strict: Some(true), ..need(TaskId::TextChat, None, None) };
    assert_eq!(
        pipeline_needs(&Pipeline::Needs { needs: vec![strict] }),
        Err("needs: need.strict needs need.model".into())
    );
    let bad = pipeline_ok(&json!({ "needs": [{ "task": "nope" }] })).unwrap_err();
    assert!(bad.starts_with("needs: need.task"), "{bad}");
    assert!(pipeline_ok(&json!(null)).is_err());
    assert!(pipeline_ok(&json!({ "preset": "duet" })).is_err());
    assert!(pipeline_ok(&json!({ "preset": "voice", "lang": 3 })).is_err());
    assert!(pipeline_ok(&json!({ "preset": "voice", "quality": "ultra" })).is_err());
    assert_eq!(pipeline_ok(&json!({ "preset": "voice", "lang": "en" })), Ok(()));
    assert_eq!(pipeline_ok(&json!({ "needs": [{ "task": "text.chat" }] })), Ok(()));
}

#[test]
fn pipeline_the_sets_gpu_memory_counts_the_cpu_stages_as_none() {
    // 3 GB (whisper) + 4 GB (llama) + 0 (Kokoro on the CPU)
    let (e, m, v) = (ears(), mouth(), voice());
    assert_eq!(session_need_b(&[stage(&e), stage(&m), stage(&v)]), 7.0 * GB);
}

#[test]
fn pipeline_a_set_that_fits_and_two_ways_it_cannot() {
    let (e, m, v) = (ears(), mouth(), voice());
    // 20 GB usable VRAM + free RAM: 7 GB together is fine.
    assert_eq!(cant_fit(&[stage(&e), stage(&m), stage(&v)], b(68.0), &[b(20.0)]), None);
    // Too much together — the refusal names every stage and the sum.
    let big = Model { need_b: Some(b(70.0)), ..model("big", 1.0) };
    let why = cant_fit(&[stage(&e), stage(&big)], b(68.0), &[b(20.0)]).unwrap();
    assert!(
        why.contains("ggml-large-v3-turbo")
            && why.contains("ollama/big")
            && why.contains("together")
            && why.contains("can hold"),
        "{why}"
    );
    // Two models that each need more than one GPU would both want hybrid, and aipro runs one hybrid
    // model at a time.
    let a = Model { id: "whisper/a".into(), need_b: Some(b(25.0)), ..model("a", 1.0) };
    let bb = Model { need_b: Some(b(25.0)), ..model("b", 1.0) };
    let hybrid = cant_fit(&[stage(&a), stage(&bb)], b(68.0), &[b(20.0)]).unwrap();
    assert!(hybrid.contains("hybrid") && hybrid.contains("whisper/a") && hybrid.contains("ollama/b"), "{hybrid}");
}

fn lease(id: &str, model: &str) -> Lease {
    serde_json::from_value(json!({
        "id": id, "app": "app", "need": {}, "task": "text.chat", "model": model,
        "served": { "model": model, "name": model, "engine": "llama", "task": "text.chat", "why": "quality",
            "note": "", "tier": "normal", "paid": false, "loaded": false, "sizeB": 0, "params": "", "quant": "" },
        "priority": "interactive", "at": 0, "beat": 0,
    }))
    .unwrap()
}
fn session(id: &str, app: &str, models: &[&str]) -> Session {
    let leases = models.iter().map(|m| lease(&format!("{id}:{m}"), m)).collect();
    Session { id: id.into(), app: app.into(), preset: None, leases, at: 0, need_b: 0 }
}

#[test]
fn pipeline_a_live_session_pins_its_models_others_do_not() {
    let a = session("s1", "app-a", &["whisper/x", "llama/y"]);
    let b = session("s2", "app-b", &["speech/z"]);
    let both = [a, b];
    assert_eq!(pinned_of(&both, None), ["whisper/x", "llama/y", "speech/z"]);
    assert_eq!(pinned_of(&both, Some("s1")), ["speech/z"]);
    assert_eq!(pinned_of(&[], None), Vec::<String>::new());
}

#[test]
fn pipeline_a_session_is_the_stages_it_still_holds() {
    let a = session("s1", "app-a", &["whisper/x", "llama/y", "speech/z"]);
    let kept = sessions_after(std::slice::from_ref(&a), &BTreeSet::from(["s1:llama/y".to_string()]));
    assert_eq!(kept[0].leases.iter().map(|l| l.model.as_str()).collect::<Vec<_>>(), ["llama/y"]);
    // The last stage gone: the session goes with it.
    assert_eq!(sessions_after(&[a], &BTreeSet::new()), vec![]);
}

// ── tests/cells.test.ts: open() ───────────────────────────────────────

/// A machine that can do the whole voice loop: whisper on the GPU, a chat model, and a voice on the CPU.
fn voice_models() -> Vec<Model> {
    let mut ms = models();
    ms.push(Model { need_b: Some(b(3.0)), ..ears() });
    ms.push(Model { langs: Some(vec!["en".into(), "cs".into()]), ..voice() });
    ms
}

/// The broker's `open`: every stage picked with no memory limit, then the set checked as a whole.
fn open<'a>(ms: &'a [Model], p: &Pipeline) -> Result<(Vec<Stage<'a>>, f64), String> {
    let reserves = Reserves::new();
    let ctx = ctx_of(ms, &hw(), &reserves, &Default::default(), &[], 4);
    let calm = ctx.calm();
    let stages = pipeline_needs(p)?
        .into_iter()
        .map(|need| pick(&need, &calm).map(|pick| Stage { need, pick }).map_err(|d| d.reason))
        .collect::<Result<Vec<_>, _>>()?;
    let roomiest = hw().gpus.iter().map(|g| usable_of(g, &reserves)).max().unwrap_or(0);
    if let Some(why) = cant_fit(&stages, ctx.fit_b(), &[roomiest]) {
        return Err(why);
    }
    let need_b = session_need_b(&stages);
    Ok((stages, need_b))
}

#[test]
fn broker_open_holds_a_whole_voice_pipeline() {
    let ms = voice_models();
    let p = Pipeline::Preset { preset: Preset::Voice, lang: Some("en".into()), quality: None };
    let (stages, need_b) = open(&ms, &p).unwrap();
    let tasks: Vec<_> =
        stages.iter().map(|s| served(s.pick.model, s.pick.task, s.pick.why, &s.pick.note).task).collect();
    assert_eq!(tasks, [TaskId::SpeechTranscribe, TaskId::TextChat, TaskId::SpeechSay].map(Task::Id));
    // The CPU voice holds no GPU memory; the ear and the mouth do.
    let of = |id: &str| vram_need(ms.iter().find(|m| m.id == id).unwrap());
    assert_eq!(of("speech/kokoro"), 0.0);
    assert_eq!(need_b, stages.iter().map(|s| of(&s.pick.model.id)).sum::<f64>());
    assert!(need_b >= 3e9);
}

#[test]
fn broker_a_pipeline_is_all_or_nothing_up_front() {
    // The ear and the mouth each want more than one GPU: both would need the hybrid slot, and aipro
    // holds one hybrid model at a time. Refused before a single model is held.
    let ms: Vec<Model> = voice_models()
        .into_iter()
        .map(|m| match m.id.as_str() {
            "whisper/ggml-large-v3-turbo" | "ollama/big:30b" => Model { need_b: Some(b(30.0)), ..m },
            _ => m,
        })
        .collect();
    let p = Pipeline::Needs {
        needs: vec![
            need(TaskId::SpeechTranscribe, None, None),
            Need { model: Some("ollama/big:30b".into()), ..need(TaskId::TextChat, None, None) },
        ],
    };
    assert!(open(&ms, &p).unwrap_err().contains("hybrid"));
}

//! Wire round-trips: each literal is JSON as aipro (TS) emits it — field order as declared, maps
//! sorted, whole numbers without `.0` — and must come back byte-identical.

use aipro_contract::*;
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::fmt::Debug;

fn rt<T: Serialize + DeserializeOwned + PartialEq + Debug>(json: &str) -> T {
    let t: T = serde_json::from_str(json).unwrap_or_else(|e| panic!("{e}: {json}"));
    assert_eq!(serde_json::to_string(&t).unwrap(), json);
    t
}

fn bad<T: DeserializeOwned + Debug>(json: &str) -> String {
    serde_json::from_str::<T>(json).expect_err(json).to_string()
}

const SERVED: &str = r#"{"model":"llama/y","name":"Y","engine":"llama","task":"text.chat","why":"quality","note":"","tier":"normal","paid":false,"loaded":false,"sizeB":4920739232,"params":"8B","quant":"Q4_K_M"}"#;

fn lease(id: &str) -> String {
    format!(
        r#"{{"id":"{id}","app":"app","need":{{}},"task":"text.chat","model":"llama/y","served":{SERVED},"priority":"interactive","at":1700000000000,"beat":1700000010000}}"#
    )
}

#[test]
fn every_string_union_round_trips() {
    fn all<T: Serialize + DeserializeOwned + PartialEq + Debug + Copy>(xs: &[T], s: fn(T) -> &'static str) {
        for &x in xs {
            assert_eq!(serde_json::to_value(x).unwrap(), json!(s(x)));
            assert_eq!(serde_json::from_value::<T>(json!(s(x))).unwrap(), x);
        }
    }
    all(TaskId::ALL, TaskId::as_str);
    all(Cap::ALL, Cap::as_str);
    all(Quality::ALL, Quality::as_str);
    all(Priority::ALL, Priority::as_str);
    all(Why::ALL, Why::as_str);
    all(Preset::ALL, Preset::as_str);
    all(DeclineKind::ALL, DeclineKind::as_str);
    all(ToolType::ALL, ToolType::as_str);
    all(Role::ALL, Role::as_str);
    all(Status::ALL, Status::as_str);
    all(Mode::ALL, Mode::as_str);
    all(ModelState::ALL, ModelState::as_str);
    all(LoraRole::ALL, LoraRole::as_str);
    all(ModelKind::ALL, ModelKind::as_str);
    all(CheckpointFamily::ALL, CheckpointFamily::as_str);
    all(Backend::ALL, Backend::as_str);
    all(Precision::ALL, Precision::as_str);
    all(ModelRole::ALL, ModelRole::as_str);
    assert_eq!(ModelState::OnDisk.as_str(), "on disk");
    assert!(bad::<Quality>(r#""Best""#).contains("unknown variant"));
}

#[test]
fn task_is_a_task_id_or_a_cap() {
    assert_eq!(rt::<Task>(r#""video.talk""#), Task::Id(TaskId::VideoTalk));
    assert_eq!(rt::<Task>(r#""translate""#), Task::Cap(Cap::Translate));
    assert!(bad::<Task>(r#""nope""#).contains("a task: a TaskId or a Cap"));
}

#[test]
fn need() {
    let n = rt::<Need>(
        r#"{"task":"text.chat","model":"hf:owner/repo:Q8_0","strict":true,"quality":"best","paid":false,"lang":"cs","edit":true}"#,
    );
    assert_eq!(n.task, Some(Task::Id(TaskId::TextChat)));
    assert_eq!(rt::<Need>("{}"), Need::default());
    rt::<Need>(r#"{"task":"translate"}"#);
}

#[test]
fn grant() {
    let ok = rt::<Grant>(&format!(r#"{{"v":1,"ok":true,"lease":{}}}"#, lease("l1")));
    let Reply::Ok(Granted { lease }) = ok else { panic!() };
    assert_eq!((lease.served.loaded, lease.served.size_b), (false, 4_920_739_232));
    let no = rt::<Grant>(r#"{"v":1,"ok":false,"kind":"busy","reason":"no room","retryAfterMs":5000,"canQueue":true}"#);
    assert_eq!(
        no,
        Reply::Declined(Declined {
            retry_after_ms: Some(5000),
            can_queue: Some(true),
            ..declined(DeclineKind::Busy, "no room")
        })
    );
    assert!(bad::<Grant>(r#"{"v":1,"ok":true}"#).contains("missing field `lease`"));
    assert!(bad::<Grant>(r#"{"v":2,"ok":false,"kind":"busy","reason":""}"#).contains("expected 1, got 2"));
    assert!(bad::<Grant>(r#"{"v":1,"ok":"yes","kind":"busy","reason":""}"#).contains("invalid type"));
}

#[test]
fn declined_kinds() {
    for k in ["busy", "unsupported", "failed"] {
        rt::<Declined>(&format!(r#"{{"v":1,"ok":false,"kind":"{k}","reason":"test"}}"#));
    }
    assert!(bad::<Declined>(r#"{"v":1,"ok":true,"kind":"busy","reason":""}"#).contains("expected false, got true"));
}

#[test]
fn pipeline() {
    assert_eq!(
        rt::<Pipeline>(r#"{"preset":"voice","lang":"en"}"#),
        Pipeline::Preset { preset: Preset::Voice, lang: Some("en".into()), quality: None }
    );
    rt::<Pipeline>(r#"{"preset":"voice","quality":"low"}"#);
    let Pipeline::Needs { needs } = rt::<Pipeline>(r#"{"needs":[{"task":"speech.transcribe"},{"task":"text.chat"}]}"#)
    else {
        panic!()
    };
    assert_eq!(needs.len(), 2);
    assert!(bad::<Pipeline>(r#"{"preset":"duet"}"#).contains("a pipeline"));
}

#[test]
fn session_grant() {
    let s = rt::<SessionGrant>(&format!(
        r#"{{"v":1,"ok":true,"session":{{"id":"s1","app":"app-a","preset":"voice","leases":[{},{}],"at":0,"needB":7516192768}}}}"#,
        lease("s1:a"),
        lease("s1:b")
    ));
    let Reply::Ok(Opened { session }) = s else { panic!() };
    assert_eq!((session.leases[1].id.as_str(), session.need_b), ("s1:b", 7_516_192_768));
    rt::<SessionGrant>(r#"{"v":1,"ok":true,"session":{"id":"s2","app":"b","leases":[],"at":0,"needB":0}}"#);
    rt::<SessionGrant>(r#"{"v":1,"ok":false,"kind":"unsupported","reason":"these models need 40 GB together"}"#);
}

#[test]
fn request() {
    let r = rt::<Request>(r#"{"v":1,"input":{"text":"Dobrý den","to":"English"}}"#);
    assert_eq!(r.input.to.as_deref(), Some("English"));
    let r = rt::<Request>(
        r#"{"wait":0,"v":1,"id":"r1","input":{"text":"What is this?","image":"blob:abc"},"params":{"seed":7,"temperature":0.2}}"#,
    );
    assert_eq!(r.params.unwrap()["seed"], json!(7));
    rt::<Request>(r#"{"v":1,"input":{"series":[1,2.5,-3,0],"horizon":12}}"#);
    rt::<Request>(
        r#"{"v":1,"input":{"text":"t","to":"cs","from":"en","labels":["a","b"],"prompt":"p","negative":"n","image":"/i.png","audio":"/a.wav","video":"/v.mp4","lyrics":"l","voice":"af_heart","lang":"cs"}}"#,
    );
    assert!(bad::<Request>(r#"{"input":{}}"#).contains("missing field `v`"));
}

#[test]
fn messages_and_tools() {
    let call = r#"{"id":"c1","type":"function","function":{"name":"get_time","arguments":"{\"tz\":\"UTC\"}"}}"#;
    let m = rt::<Input>(&format!(
        r#"{{"messages":[{{"role":"system","content":"be brief"}},{{"role":"user","content":"look","images":["/a.png"]}},{{"role":"assistant","content":"","tool_calls":[{call}]}},{{"role":"tool","content":"12:00","tool_call_id":"c1"}}]}}"#
    ));
    assert_eq!(m.messages.unwrap()[2].tool_calls.as_ref().unwrap()[0].function.name, "get_time");
    rt::<ToolReply>(&format!(r#"{{"text":"","tool_calls":[{call}]}}"#));
    rt::<ToolReply>(r#"{"text":"done","tool_calls":[]}"#);
    assert!(
        bad::<ToolCall>(r#"{"id":"c","type":"tool","function":{"name":"f","arguments":"{}"}}"#)
            .contains("unknown variant")
    );
}

#[test]
fn response() {
    let ok = rt::<Response>(&format!(
        r#"{{"v":1,"ok":true,"id":"t","served":{SERVED},"output":{{"kind":"value","value":"Hello"}},"ms":0}}"#
    ));
    let Reply::Ok(Done { output: Output::Value { value }, .. }) = ok else { panic!() };
    assert_eq!(value, json!("Hello"));
    let files = rt::<Response>(&format!(
        r#"{{"v":1,"ok":true,"id":"img","served":{SERVED},"output":{{"kind":"files","files":[{{"path":"/out/a.png","mime":"image/png","blob":"","meta":{{"seed":7,"steps":8}}}},{{"path":"/out/b.wav","mime":"audio/wav","blob":"b1"}}]}},"ms":1234}}"#
    ));
    let Reply::Ok(Done { output: Output::Files { files }, ms, .. }) = files else { panic!() };
    assert_eq!((files.len(), ms), (2, 1234));
    rt::<Response>(r#"{"v":1,"ok":false,"kind":"failed","reason":"the model broke"}"#);
    let e = bad::<Response>(&format!(
        r#"{{"v":1,"ok":true,"id":"t","served":{SERVED},"output":{{"kind":"text"}},"ms":0}}"#
    ));
    assert!(e.contains("unknown variant `text`"), "{e}");
    assert!(bad::<Response>(r#"{"v":1,"ok":true,"id":"t"}"#).contains("missing field `served`"));
}

#[test]
fn values_keep_their_shape() {
    let t = rt::<Transcript>(
        r#"{"text":"hi there","lang":"en","segments":[{"start":0,"end":1.52,"text":"hi there","words":[{"word":"hi","start":0,"end":0.4,"p":0.98},{"word":"there","start":0.4,"end":1.52,"p":1}]}]}"#,
    );
    assert_eq!(t.segments[0].words[1].p, 1.0);
    // data.forecast's value: an opaque object (its keys come back sorted).
    rt::<Output>(r#"{"kind":"value","value":{"forecast":[1,2],"high":[2,3],"low":[0.5,1]}}"#);
}

#[test]
fn chunk() {
    assert_eq!(rt::<Chunk>(r#"{"type":"delta","text":"Hel"}"#), Chunk::Delta { text: "Hel".into() });
    assert_eq!(rt::<Chunk>(r#"{"type":"progress"}"#), Chunk::Progress(Progress::default()));
    rt::<Chunk>(
        r#"{"type":"progress","pct":0.25,"phase":"generate","note":"step 2/8","rate":1.5,"avg":1.25,"unit":"s/image","step":2,"steps":8,"mode":"hybrid","modeDetail":"layer by layer from RAM"}"#,
    );
    rt::<Chunk>(r#"{"type":"progress","pct":-1,"phase":"download","rate":0}"#);
    assert!(bad::<Chunk>(r#"{"type":"done"}"#).contains("unknown variant"));
    // the OpenAI address's kinds: an aio caller, whose decoder knows two, never gets them
    let think = rt::<Chunk>(r#"{"type":"reasoning","text":"hm"}"#);
    let tool = rt::<Chunk>(r#"{"type":"tool","index":0,"id":"c1","name":"f","arguments":"{"}"#);
    let more = rt::<Chunk>(r#"{"type":"tool","index":0,"arguments":"}"}"#);
    let usage = rt::<Chunk>(r#"{"type":"usage","prompt":5,"completion":3}"#);
    assert!([think, tool, more, usage].iter().all(|c| !c.classic()));
    assert!(Chunk::Delta { text: String::new() }.classic() && Chunk::Progress(Progress::default()).classic());
}

#[test]
fn state_reqs() {
    let s = rt::<AiproState>(
        r#"{"broker":{"reqs":[{"id":"r1","app":"notes","task":"text.chat","model":"llama/y","status":"active","pct":0.5,"phase":"run","note":"","rate":42.5,"avg":40,"unit":"tok/s","at":1700000000000,"end":0,"boost":-1,"ran":1700000000500,"priority":"background"},{"id":"r2","app":"x","task":null,"model":"","status":"refused","pct":-1,"phase":"","note":"no model","rate":0,"avg":0,"unit":"","at":1,"end":1}]}}"#,
    );
    assert_eq!(s.broker.reqs[1].task, None);
    assert!(LIVE.contains(&s.broker.reqs[0].status));
}

#[test]
fn capability_and_models() {
    let c = rt::<Vec<Capability>>(
        r#"[{"task":"video.talk","label":"Talking head","about":"face + voice → video","takes":"{ image, audio }","gives":"files: video","qualities":["normal","best"],"now":true,"paidOnly":false,"defaults":{"normal":"media/a","best":"media/b"}},{"task":"text","label":"text","about":"","qualities":[],"now":false,"paidOnly":true,"defaults":{}}]"#,
    );
    assert_eq!(c[0].defaults[&Quality::Best], "media/b");
    let spec = r#"{"id":"ltx-2","kind":"i2v","name":"LTX-2","repo":"Lightricks/LTX-2","revision":"0123abc","pipeline":"LTX2Pipeline","backend":"comfy","params":"19B","precision":"bf16","singleFileName":"ltx-2-19b.safetensors","license":"LTX-2 Community License","sizeBytes":57700000000,"vramGB":29,"streams":true,"multiGpu":true,"audioDriven":true,"audioGuidance":3,"audioScale":1,"companions":["gemma-3"],"role":"talk","uncensored":true,"maxPixels":921600,"minPixels":409600,"sizeMultiple":32,"steps":40,"guidance":4.5,"secPerMpStep":0.35,"fps":24,"frameMultiple":8,"maxFrames":241,"note":"talks","baseFamily":"sdxl","tier":"Fastest"}"#;
    let m = rt::<ModelInfo>(&format!(
        r#"{{"id":"ltx-2","name":"LTX-2","engine":"media","tasks":["video.animate","video.talk"],"tiers":{{"video.animate":"best","video.talk":"normal"}},"defaultFor":["video.talk"],"state":"on disk","sizeB":57700000000,"needB":29000000000,"params":"19B","quant":"bf16","langs":["en"],"edits":false,"license":"non-commercial","spec":{spec},"byName":true}}"#
    ));
    let f = m.spec.unwrap();
    assert_eq!((f.spec.vram_gb, f.tier), (29.0, Some(aipro_contract::Tier::Fastest)));
    rt::<ModelInfo>(
        r#"{"id":"ollama/qwen3:1.7b","name":"Qwen3 1.7B","engine":"ollama","tasks":["text.chat"],"tiers":{},"defaultFor":[],"state":"download","sizeB":0,"needB":0,"params":"","quant":""}"#,
    );
    rt::<ModelSpec>(
        r#"{"id":"u","kind":"t2i","name":"U","repo":"o/r","revision":"r","pipeline":"P","singleFile":"/m.safetensors","configRepo":"o/base","params":"2B","precision":"mixed","license":"MIT","sizeBytes":1,"vramGB":0.49,"streams":false,"multiGpu":false,"maxPixels":0,"sizeMultiple":1,"steps":1,"guidance":0,"secPerMpStep":0.1,"note":""}"#,
    );
}

#[test]
fn loras_and_tokens() {
    let l = rt::<Vec<LoraFile>>(
        r#"[{"name":"pony.safetensors","sizeB":228456789,"family":"sdxl","label":"SDXL / Pony","title":"Pony style","role":"image","models":["sdxl"]},{"name":"fast.safetensors","sizeB":1,"family":null,"label":"","title":"","role":"video","models":[],"steps":8}]"#,
    );
    assert_eq!(
        (l[0].name.as_str(), l[0].family.as_deref(), l[0].role),
        ("pony.safetensors", Some("sdxl"), LoraRole::Image)
    );
    assert_eq!((l[0].size_b, l[0].models.as_slice(), l[0].steps), (228456789, &["sdxl".to_string()][..], None));
    assert_eq!((l[1].family.as_deref(), l[1].role, l[1].steps), (None, LoraRole::Video, Some(8)));
    let t = rt::<TokenCount>(r#"{"count":12,"limit":0}"#);
    assert_eq!((t.count, t.limit), (12, 0));
}

#[test]
fn need_ok_ports_lib_test() {
    let ok = |v: Value| need_ok(&v);
    assert_eq!(ok(json!({ "task": "translate" })), Ok(()));
    assert_eq!(ok(json!({ "model": "m", "strict": true })), Ok(()));
    assert_eq!(ok(json!({ "task": "text.chat", "model": "m" })), Ok(()));
    assert_eq!(ok(json!({})), Err("need: give a task, a model, or both".into()));
    assert_eq!(ok(json!({ "task": "", "model": 0 })), Err("need: give a task, a model, or both".into()));
    assert!(ok(json!({ "task": "nope" })).unwrap_err().starts_with("need.task: one of text.chat, text.translate,"));
    assert!(ok(json!({ "task": 5 })).unwrap_err().ends_with("audio.effects, data.forecast"));
    assert_eq!(ok(json!({ "task": "text", "strict": true })), Err("need.strict needs need.model".into()));
    for v in [json!(null), json!("text"), json!(1), json!(false)] {
        assert_eq!(ok(v), Err("need: { task?, model?, strict?, quality?, paid? }".into()));
    }
}

#[test]
fn helpers() {
    assert_eq!((TASKS.len(), CAPS.len()), (23, 15));
    assert!(TASKS.iter().all(|t| is_task(t.as_str())) && CAPS.iter().all(|c| is_task(c.as_str())));
    assert!(!is_task("nope") && !is_task("Text"));
    assert_eq!(LIVE, [Status::Queued, Status::Active]);
    assert_eq!((V, LEASE_TTL_MS, BEAT_MS), (1, 30_000, 10_000));
    assert_eq!(
        serde_json::to_string(&declined(DeclineKind::Unsupported, "no model")).unwrap(),
        r#"{"v":1,"ok":false,"kind":"unsupported","reason":"no model"}"#
    );
}

#[test]
fn peer_types_is_the_published_source() {
    assert!(PEER_TYPES.starts_with("// aipro's contract as types only"));
    for s in TASKS.iter().map(|t| t.as_str()).chain(CAPS.iter().map(|c| c.as_str())) {
        assert!(PEER_TYPES.contains(&format!("\"{s}\"")), "{s}");
    }
}
#[test]
fn both_keys_read_as_needs() {
    let p: aipro_contract::Pipeline =
        serde_json::from_str(r#"{"preset":"voice","needs":[{"task":"text.chat"}]}"#).unwrap();
    assert!(matches!(p, aipro_contract::Pipeline::Needs { .. }));
    let q: aipro_contract::Pipeline = serde_json::from_str(r#"{"preset":"voice"}"#).unwrap();
    assert!(matches!(q, aipro_contract::Pipeline::Preset { .. }));
}

#[test]
fn a_ts_row_with_a_media_runs_last_progress_round_trips() {
    // The TS aipro spread each progress chunk onto the request's row, so its saved rows carry
    // the media fields too; they load and are written back as they were.
    let r: Req = rt(
        r#"{"id":"m1","app":"t2v","task":"video.generate","model":"media/wan","status":"done","pct":1,"phase":"denoise","note":"","rate":0,"avg":0,"unit":"","at":1,"end":2,"step":30,"steps":30,"mode":"hybrid","modeDetail":"2 cards"}"#,
    );
    assert_eq!((r.step, r.mode, r.mode_detail.as_deref()), (Some(30), Some(Mode::Hybrid), Some("2 cards")));
}

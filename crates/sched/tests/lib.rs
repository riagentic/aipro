//! tests/lib.test.ts — the parts on these modules (the rest: pick, models, hw, catalog … crates).
mod common;

use aipro_contract::Status::{Active, Done, Queued};
use aipro_contract::{Cap, Input, Msg, Req, Role, ToolCall};
use aipro_sched::linger::lingering;
use aipro_sched::load::{MINUTE_MS, add_busy, load_per_minute, trim_load};
use aipro_sched::openai::{ask_of, error_of, need_of, reply_of, sse_of, who_of};
use aipro_sched::params::{TEXT_PARAMS, check_params};
use aipro_sched::plain::plain;
use aipro_sched::priority::{NO_POLICY, NO_SHARE, Waiting, start_gate};
use aipro_sched::same::changed;
use aipro_sched::schedule::Facts;
use aipro_sched::tasks::{from_reply, to_call};
use aipro_sched::transcript::{RawSegment, segments_of};
use common::req;
use serde_json::{Value, json};
use std::collections::BTreeMap;

fn params(v: Value) -> BTreeMap<String, Value> {
    serde_json::from_value(v).expect("an object")
}
fn input(v: Value) -> Input {
    serde_json::from_value(v).expect("an input")
}
fn no_params() -> BTreeMap<String, Value> {
    BTreeMap::new()
}

#[test]
fn to_call_aipro_owns_the_prompt_fixed_tasks_skip_reasoning() {
    let c = to_call(Cap::Translate, "m", &input(json!({ "text": "Hallo", "to": "English" })), &no_params()).unwrap();
    assert_eq!(c.path, "/v1/chat/completions");
    assert_eq!(c.body["reasoning_effort"], "none");
    let ms = c.body["messages"].as_array().unwrap();
    assert_eq!(ms.iter().map(|m| &m["role"]).collect::<Vec<_>>(), ["user"]); // no system prompt
    let content = ms[0]["content"].as_str().unwrap();
    assert!(content.contains("into English") && content.ends_with("\n\nHallo"));
    assert_eq!(
        to_call(Cap::Text, "m", &input(json!({ "text": "hi" })), &no_params()).unwrap().body.get("reasoning_effort"),
        None
    );
    assert!(to_call(Cap::Translate, "m", &input(json!({ "text": "x" })), &no_params()).unwrap_err().contains("to:"));
    assert!(
        to_call(Cap::Image, "m", &input(json!({ "prompt": "x" })), &no_params())
            .unwrap_err()
            .contains("not a text task")
    );
}

#[test]
fn from_reply_stable_output_per_task() {
    let chat = json!({ "choices": [{ "message": { "content": " Sure: SPAM. " } }] });
    assert_eq!(from_reply(Cap::Text, &Input::default(), &chat, false), json!("Sure: SPAM."));
    assert_eq!(
        from_reply(Cap::Classify, &input(json!({ "labels": ["ham", "spam"] })), &chat, false),
        json!({ "label": "spam", "raw": "Sure: SPAM." })
    );
}

#[test]
fn check_params_per_request_settings_only_nothing_that_reloads_a_model() {
    assert_eq!(check_params(TEXT_PARAMS, &params(json!({ "seed": 1, "temperature": 0.2 }))), None);
    let no = check_params(TEXT_PARAMS, &params(json!({ "seed": 1, "num_ctx": 32768, "n_gpu_layers": 99 })));
    // keys in sorted order (TS: as sent)
    assert!(no.unwrap().starts_with("params n_gpu_layers, num_ctx not accepted"));
}

#[test]
fn load_per_minute_requests_at_once_per_minute_trimmed_ones_kept() {
    const M: u64 = MINUTE_MS;
    let now = 10 * M + M / 2; // half of minute 10 has passed
    let r = |ran, end| Req { ran, ..req("", "", "", Done, end, 0) };
    let listed = [
        r(Some(6 * M + M / 2), 7 * M), // half of minute 6
        r(Some(10 * M), 0),            // running: all of minute 10 so far
        r(None, 8 * M + 1),            // never ran
    ];
    let kept = add_busy(BTreeMap::new(), &r(Some(5 * M), 7 * M), now); // trimmed: minutes 5–6
    assert_eq!(load_per_minute(&listed, now, kept.clone(), 6), [1.0, 1.5, 0.0, 0.0, 0.0, 1.0]);
    assert_eq!(load_per_minute(&[], now, BTreeMap::new(), 2), [0.0, 0.0]);
    assert_eq!(trim_load(kept, 65 * M).keys().collect::<Vec<_>>(), [&6]); // 60 min back
}

#[test]
fn transcript_whispers_pieces_to_timed_whole_words() {
    let raw: Vec<RawSegment> = serde_json::from_value(json!([{
        "start": 0, "end": 1.8, "text": " Hello world, a test",
        "words": [
            { "word": "[_BEG_]", "start": 0, "end": 0 },
            { "word": " Hello", "start": 0.05, "end": 0.35 },
            { "word": " world", "start": 0.35, "end": 0.66, "probability": 0.9 },
            { "word": ",", "start": 0.7, "end": 0.72, "probability": 0.4 },
            { "word": " a", "start": 1.18, "end": 1.23 },
            { "word": " te", "start": 1.65, "end": 1.7 },
            { "word": "st", "start": 1.7, "end": 1.75 },
        ],
    }]))
    .unwrap();
    let s = &segments_of(&raw)[0];
    assert_eq!(s.text, "Hello world, a test");
    assert_eq!(
        serde_json::to_value(&s.words).unwrap(),
        json!([
            { "word": "Hello", "start": 0.05, "end": 0.35, "p": 1 },
            { "word": "world,", "start": 0.35, "end": 0.72, "p": 0.4 }, // its least sure piece
            { "word": "a", "start": 1.18, "end": 1.23, "p": 1 },
            { "word": "test", "start": 1.65, "end": 1.75, "p": 1 },
        ])
    );
}

#[test]
fn tools_tool_turns_pass_through_a_tools_ask_answers_text_and_tool_calls() {
    let call =
        json!({ "id": "c1", "type": "function", "function": { "name": "read_file", "arguments": "{\"path\":\"a\"}" } });
    let tc: ToolCall = serde_json::from_value(call.clone()).unwrap();
    let m =
        |role, content: &str| Msg { role, content: content.into(), images: None, tool_calls: None, tool_call_id: None };
    let messages = vec![
        m(Role::User, "read a"),
        Msg { tool_calls: Some(vec![tc]), ..m(Role::Assistant, "") },
        Msg { tool_call_id: Some("c1".into()), ..m(Role::Tool, "hi") },
    ];
    let i = Input { messages: Some(messages), ..Input::default() };
    let c = to_call(Cap::Text, "m", &i, &params(json!({ "tools": [{ "type": "function" }] }))).unwrap();
    let ms = &c.body["messages"];
    assert_eq!(ms[1]["tool_calls"], json!([call]));
    assert_eq!(ms[2]["tool_call_id"], "c1");
    assert_eq!(ms[0].get("tool_calls"), None);
    let reply = json!({ "choices": [{ "message": { "content": " ok ", "tool_calls": [call] } }] });
    assert_eq!(from_reply(Cap::Text, &Input::default(), &reply, true), json!({ "text": "ok", "tool_calls": [call] }));
    assert_eq!(from_reply(Cap::Text, &Input::default(), &reply, false), json!("ok"));
}

#[test]
fn openai_openais_chat_to_aipros_ask_and_back() {
    assert_eq!(who_of(Some("Bearer my-agent")), "my-agent");
    assert_eq!(who_of(Some("Bearer sk-NOT A NAME")), "openai");
    assert_eq!(who_of(None), "openai");
    // a real key, sent by habit: never kept as a name
    assert_eq!(who_of(Some("Bearer 0123456789abcdef0123456789abcdef")), "openai");
    assert_eq!(who_of(Some("Bearer sk-abc123")), "openai");
    let (need, r) = ask_of(
        &json!({
            "model": "gpt-4o",
            "max_completion_tokens": 50,
            "temperature": 0.1,
            "tools": [],
            "user": "ignored",
            "messages": [
                { "role": "developer", "content": "be brief" },
                { "role": "user", "content": [
                    { "type": "text", "text": "what is this?" },
                    { "type": "image_url", "image_url": { "url": "data:image/png;base64,AA" } },
                ] },
            ],
        }),
        "r1",
    )
    .unwrap();
    assert_eq!(serde_json::to_value(&need).unwrap(), json!({ "task": "vision.read" })); // a picture → vision
    assert_eq!(r.params, Some(params(json!({ "temperature": 0.1, "max_tokens": 50 }))));
    assert_eq!(
        serde_json::to_value(&r.input.messages).unwrap(),
        json!([
            { "role": "system", "content": "be brief" },
            { "role": "user", "content": "what is this?", "images": ["data:image/png;base64,AA"] },
        ])
    );
    assert_eq!(serde_json::to_value(need_of(Some("text.code"), &[])).unwrap(), json!({ "task": "text.code" }));
    assert_eq!(
        serde_json::to_value(need_of(Some("llama/x"), &[])).unwrap(),
        json!({ "task": "text.chat", "model": "llama/x" })
    );
    assert_eq!(ask_of(&json!({ "messages": [] }), "r2").unwrap_err(), "messages: a non-empty list");
    assert_eq!(error_of("busy", "x").0, 503);
    assert_eq!(serde_json::to_value(reply_of(&json!("hi"))).unwrap(), json!({ "text": "hi", "tool_calls": [] }));
}

#[test]
fn openai_stream_piece_is_openais_chunk() {
    // new: the exact wire line (no TS assertion; the shape and field order of lib/openai.ts)
    assert_eq!(
        sse_of("r1", "m", 1_700_000_000_999, &json!({ "content": "hi" }), None),
        "data: {\"id\":\"chatcmpl-r1\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n"
    );
}

#[test]
fn a_request_refused_for_room_does_not_hold_the_queue() {
    // `big` was tried at 5 000 and answered "no room": it keeps its arrival (1 000) for fairness,
    // but the head of the load order goes to the model that has not tried yet.
    let mut big = req("r1", "gn", "big", Queued, 0, 1_000);
    big.ran = Some(5_000);
    let fit = req("r2", "gn", "fit", Queued, 0, 2_000);
    let me = Waiting::from(&fit);
    let reqs = [big, fit.clone()];
    let f = Facts::default();
    let gate = start_gate(&NO_POLICY, &NO_SHARE, me, &reqs, false, 1, 6_000, &f);
    assert_eq!(gate, None, "fit waits behind a model that cannot load");
    // nor does it end a loaded model's turn for room it can never use
    let mut late = req("r3", "gn", "big", Queued, 0, 0);
    late.ran = Some(5_900);
    let mine = req("r5", "gn", "small", Queued, 0, 6_000);
    let me = Waiting::from(&mine);
    let f = Facts { loaded: vec!["small".into()], ..Facts::default() };
    let gate = start_gate(&NO_POLICY, &NO_SHARE, me, &[late], true, 1, 6_000, &f);
    assert_eq!(gate, None, "the loaded model ends its turn for a model that cannot load");
}

#[test]
fn linger_a_finished_request_stays_3_s_fades_1_s_or_yields_to_its_apps_next() {
    let r = |id, app, status, at, end| req(id, app, "", status, end, at);
    const T: u64 = 100_000;
    let ids = |now, reqs: &[Req]| -> Vec<String> {
        lingering(reqs, now).iter().map(|x| format!("{}{}", x.r.id, if x.fading { "~" } else { "" })).collect()
    };
    let done = r("a1", "gn", Done, T - 500, T);
    assert_eq!(ids(T + 1_000, std::slice::from_ref(&done)), ["a1"]); // still shown
    assert_eq!(ids(T + 3_500, std::slice::from_ref(&done)), ["a1~"]); // fading
    assert!(ids(T + 4_100, std::slice::from_ref(&done)).is_empty()); // gone
    // the same app's next request takes its place at once; another app's does not
    assert_eq!(ids(T + 1_000, &[done.clone(), r("a2", "gn", Active, T + 900, 0)]), ["a2"]);
    assert_eq!(ids(T + 1_000, &[done, r("b1", "isay", Active, T + 900, 0)]), ["a1", "b1"]);
}

#[test]
fn tasks_json_object_goes_out_as_a_schema() {
    let hi = input(json!({ "text": "hi" }));
    let c = to_call(Cap::Text, "m", &hi, &params(json!({ "response_format": { "type": "json_object" } }))).unwrap();
    assert_eq!(
        c.body["response_format"],
        json!({ "type": "json_schema", "json_schema": { "name": "object", "schema": { "type": "object" } } })
    );
    let own = json!({ "type": "json_schema", "json_schema": { "name": "x", "schema": {} } });
    assert_eq!(
        to_call(Cap::Text, "m", &hi, &params(json!({ "response_format": own }))).unwrap().body["response_format"],
        own
    );
}

#[test]
fn plain_a_cause_the_user_can_act_on_the_engines_line_after_it() {
    assert_eq!(
        plain("llama_model_load: error loading model architecture: unknown model architecture: 'qwen9'"),
        "this llama.cpp build cannot run \"qwen9\" models yet — a newer build can — llama_model_load: error loading model architecture: unknown model architecture: 'qwen9'"
    );
    assert!(
        plain("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB")
            .starts_with("ran out of GPU memory — ")
    );
    assert_eq!(plain("ran out of GPU memory"), "ran out of GPU memory"); // said once
    assert_eq!(plain("something new"), "something new");
}

#[test]
fn same_changed_only_what_differs() {
    // new (no TS test): by content, absent ≠ null, extra fields of prev ignored
    let prev = json!({ "a": 1, "b": [1, 2], "c": "x" });
    let next = json!({ "a": 1, "b": [1, 3], "d": null });
    assert_eq!(Value::Object(changed(&prev, &next)), json!({ "b": [1, 3], "d": null }));
}

#[test]
fn tasks_inline_images_local_paths_become_data_urls() {
    // new (no TS test): base64 with padding, mime by extension, URLs pass
    let m = Msg {
        role: Role::User,
        content: String::new(),
        images: Some(vec!["/a.PNG".into(), "/b.jpg".into(), "https://x/y.png".into()]),
        tool_calls: None,
        tool_call_id: None,
    };
    let read = |p: &str| Ok::<_, ()>(if p == "/a.PNG" { b"hi!".to_vec() } else { b"ab".to_vec() });
    let out = aipro_sched::tasks::inline_images(&[m], read).unwrap();
    assert_eq!(
        out[0].images.as_deref().unwrap(),
        ["data:image/png;base64,aGkh", "data:image/jpeg;base64,YWI=", "https://x/y.png"]
    );
}

#[test]
fn only_the_newest_images_go() {
    use aipro_sched::tasks::newest_images;
    let m = |text: &str, n: usize| Msg {
        role: Role::User,
        content: text.into(),
        images: (n > 0).then(|| (0..n).map(|i| format!("{text}{i}")).collect()),
        tool_calls: None,
        tool_call_id: None,
    };
    let ms = [m("a", 2), m("b", 0), m("c", 2), m("d", 1)];
    let got = newest_images(&ms, 4);
    let shown: Vec<_> = got.iter().map(|m| (m.content.as_str(), m.images.clone().unwrap_or_default())).collect();
    let note = "[1 earlier image left out: the model reads at most 4 a request]";
    assert_eq!(shown[0], (format!("a\n{note}").as_str(), vec!["a1".to_string()]));
    assert_eq!(&got[1..], &ms[1..], "the newest 3 stay as they were");
    assert_eq!(newest_images(&ms, 5), ms, "under the limit: unchanged");
    assert_eq!(newest_images(&[m("", 2)], 0)[0].images, None);
}

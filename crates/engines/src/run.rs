//! One request → the engine that serves its model.

use std::collections::BTreeMap;
use std::sync::Arc;

use aipro_contract::{Cap, Chunk, FunctionCall, Input, Output, ToolCall, ToolType};
use aipro_io::blobs::{BlobStore, local_input, publish};
use aipro_io::paths;
use aipro_io::proc::POLICY;
use aipro_pick::models::{Model, vram_need};
use aipro_runners::fitq::{MAX_IMAGES, fitq_pack};
use aipro_runners::speed::{Speedo, sse_lines};
use aipro_sched::params::{TEXT_PARAMS, check_params};
use aipro_sched::tasks::{from_reply, inline_images, newest_images, to_call};
use serde_json::{Map, Value, json};

use crate::engines::engine_for;
use crate::room::ensure_room_spill;
use crate::{LOOPBACK, now_ms};

/// A request's progress as the caller sees it, and whether the model would fit this machine's
/// GPUs whole were they empty: hybrid or RAM then means something holds the room — worth the
/// user's look.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Progress {
    pub p: aipro_contract::Progress,
    pub fits_gpu: Option<bool>,
}

impl Progress {
    pub fn new(phase: &str, pct: Option<f64>, note: Option<String>) -> Self {
        let p = aipro_contract::Progress { phase: Some(phase.into()), pct, note, ..Default::default() };
        Progress { p, fits_gpu: None }
    }
}

pub type Say = Arc<dyn Fn(Progress) + Send + Sync>;
pub type Emit = Arc<dyn Fn(Chunk) + Send + Sync>;

#[derive(Clone)]
pub struct RunCtx {
    pub model: Model,
    /// External runtimes only.
    pub endpoint: String,
    /// The engine capability the asked task runs as.
    pub task: Cap,
    pub input: Input,
    pub params: BTreeMap<String, Value>,
    pub progress: Say,
    /// What a streaming caller gets as it comes: generated text, each progress step.
    pub chunk: Emit,
    /// Model ids this request may not take — never freed.
    pub in_use: Vec<String>,
    /// A caller on another machine: output files go out as blobs.
    pub remote: bool,
}

/// The largest picture read into a request.
const IMAGE_MAX_B: u64 = 64 << 20;

/// A picture's bytes: a regular file of a sane size (a device or a pipe would never end).
fn read_image(p: &str) -> Result<Vec<u8>, String> {
    let m = std::fs::metadata(p).map_err(|e| format!("{p}: {e}"))?;
    if !m.is_file() || m.len() > IMAGE_MAX_B {
        return Err(format!("{p}: not a picture file of at most {} MB", IMAGE_MAX_B >> 20));
    }
    std::fs::read(p).map_err(|e| format!("{p}: {e}"))
}

/// An error the server sent mid-stream (llama-server: the context is full): the answer so far is
/// cut, never whole.
fn stream_error(j: &Value) -> Option<String> {
    let e = j.get("error").filter(|e| !e.is_null())?;
    Some(e["message"].as_str().or(e.as_str()).map_or_else(|| e.to_string(), String::from))
}

/// A file of this machine a caller on another one named: it has no path here, only blobs (or the
/// bytes or web address of a picture; a voice by name).
fn names_a_path(i: &Input) -> Option<&str> {
    let here = |r: &&str| !["blob:", "data:", "http:", "https:"].iter().any(|s| r.starts_with(s));
    let files = [&i.image, &i.audio, &i.video].into_iter().flatten().map(String::as_str);
    let shown = i.messages.iter().flatten().flat_map(|m| m.images.iter().flatten()).map(String::as_str);
    let voice = i.voice.as_deref().filter(|v| v.contains('/'));
    files.chain(shown).chain(voice).filter(here).find(|r| !r.is_empty())
}

/// Ollama · LM Studio · llama.cpp: one OpenAI-compatible call.
pub async fn open_ai(ctx: &RunCtx) -> Result<Output, String> {
    let i = &ctx.input;
    let mut input = i.clone();
    let read = |ms: Vec<aipro_contract::Msg>| async move {
        tokio::task::spawn_blocking(move || inline_images(&ms, read_image)).await.map_err(|e| e.to_string())?
    };
    if let Some(ms) = &i.messages {
        // TensorFold refuses a request past its most images
        let fitq = ctx.model.path.as_deref().and_then(fitq_pack).is_some();
        input.messages = Some(read(if fitq { newest_images(ms, MAX_IMAGES) } else { ms.clone() }).await?);
    } else if let (Some(image), Cap::Vision) = (&i.image, ctx.task) {
        let user = aipro_contract::Msg {
            role: aipro_contract::Role::User,
            content: i.text.clone().unwrap_or_else(|| "Describe this image.".into()),
            images: Some(vec![image.clone()]),
            tool_calls: None,
            tool_call_id: None,
        };
        input.messages = Some(read(vec![user]).await?);
    }
    if let Some(bad) = check_params(TEXT_PARAMS, &ctx.params) {
        return Err(bad);
    }
    let c = to_call(ctx.task, &ctx.model.name, &input, &ctx.params)?;
    // Referee only on a machine aipro has measured itself (tests never have).
    let measured = !POLICY.read().unwrap_or_else(|e| e.into_inner()).hw.gpus.is_empty();
    let _turn = if !ctx.model.loaded && !ctx.model.paid && measured {
        // Cold load: the referee frees idle models until one GPU has the room; Ollama keeps what
        // still does not fit in RAM.
        (ctx.progress)(Progress::new("load", None, Some("making room".into())));
        Some(ensure_room_spill(vram_need(&ctx.model) as u64, 0, &ctx.in_use, None).await?.1)
    } else {
        None
    };
    (ctx.progress)(Progress::new(if ctx.model.loaded { "run" } else { "load" }, None, None));
    let tools = ctx.params.get("tools").and_then(Value::as_array).is_some_and(|t| !t.is_empty());
    Ok(Output::Value { value: from_reply(ctx.task, &ctx.input, &stream(ctx, c.body).await?, tools) })
}

/// Streamed chat completion: live tok/s while it generates; returns the same shape as a
/// non-streamed reply.
async fn stream(ctx: &RunCtx, mut body: Map<String, Value>) -> Result<Value, String> {
    body.insert("stream".into(), json!(true));
    body.insert("stream_options".into(), json!({ "include_usage": true }));
    // no deadline: a long answer runs until done or cancelled (the caller drops it)
    let url = format!("{}/v1/chat/completions", ctx.endpoint);
    let mut res = LOOPBACK.post(&url).json(&body).send().await.map_err(|e| e.to_string())?;
    if !res.status().is_success() {
        let status = res.status().as_u16();
        let text = res.text().await.unwrap_or_default();
        return Err(format!("{status} {}", text.chars().take(300).collect::<String>()));
    }
    // Prefill: the prompt's tokens over the time to the first token.
    let sent = now_ms();
    let (mut first, mut prompt, mut cached) = (None::<u64>, 0u64, 0u64);
    let mut sp = Speedo::default();
    let mut buf: Vec<u8> = vec![];
    let mut text = String::new();
    let mut calls: Vec<ToolCall> = vec![];
    let mut shown = 0;
    // The stream says it ended: `[DONE]`, or a choice's finish. A connection that merely goes
    // quiet is an engine that died mid-answer, not a short answer.
    let mut done = false;
    let say = |sp: &Speedo, phase: Option<&str>, rate: Option<f64>, prefill: Option<f64>| {
        let s = sp.read(now_ms());
        let p = aipro_contract::Progress {
            phase: phase.map(String::from),
            rate: Some(rate.unwrap_or(s.rate)),
            avg: Some(s.avg),
            unit: Some("tok/s".into()),
            note: Some(format!("{} tokens", sp.total())),
            prefill,
            ..Default::default()
        };
        (ctx.progress)(Progress { p, fits_gpu: None });
    };
    while let Some(bytes) = res.chunk().await.map_err(|e| e.to_string())? {
        buf.extend_from_slice(&bytes);
        // whole lines only: a character split between reads never breaks
        let end = buf.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
        let lines = String::from_utf8_lossy(&buf[..end]).into_owned();
        buf.drain(..end);
        for e in sse_lines(&lines).0 {
            if e == "[DONE]" {
                done = true;
                continue;
            }
            let j: Value = serde_json::from_str(e).map_err(|err| format!("{err}: {e}"))?;
            if let Some(why) = stream_error(&j) {
                return Err(why);
            }
            if !j["choices"][0]["finish_reason"].is_null() {
                done = true;
            }
            if j["choices"][0]["finish_reason"] == "length" {
                (ctx.chunk)(Chunk::Length);
            }
            let d = &j["choices"][0]["delta"];
            let some = |k: &str| d[k].as_str().is_some_and(|s| !s.is_empty());
            if some("content") || some("reasoning_content") || some("reasoning") {
                sp.add(now_ms(), 1);
                first.get_or_insert_with(now_ms);
            }
            if let Some(c) = d["content"].as_str().filter(|c| !c.is_empty()) {
                text += c;
                (ctx.chunk)(Chunk::Delta { text: c.into() });
            }
            if let Some(r) = d["reasoning_content"].as_str().or(d["reasoning"].as_str()).filter(|r| !r.is_empty()) {
                (ctx.chunk)(Chunk::Reasoning { text: r.into() });
            }
            if let Some(ts) = d["tool_calls"].as_array() {
                ts.iter().for_each(|t| {
                    add_call(&mut calls, t);
                    (ctx.chunk)(tool_piece(t, calls.len()));
                });
                sp.add(now_ms(), 1);
                first.get_or_insert_with(now_ms);
            }
            sp.set_total(j["usage"]["completion_tokens"].as_u64().unwrap_or(0));
            prompt = j["usage"]["prompt_tokens"].as_u64().unwrap_or(prompt);
            cached = j["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(cached);
            if j["usage"].is_object() {
                (ctx.chunk)(Chunk::Usage { prompt, completion: sp.total() });
            }
        }
        if sp.total() > 0 && now_ms() - shown > 300 {
            shown = now_ms();
            say(&sp, Some("generate"), None, None);
        }
    }
    say(&sp, None, Some(0.0), first.and_then(|f| prefill_rate(prompt.saturating_sub(cached), f - sent)));
    if !done {
        return Err(format!("the answer was cut short: the engine stopped after {} tokens", sp.total()));
    }
    let mut message = json!({ "content": text });
    if !calls.is_empty() {
        message["tool_calls"] = json!(calls);
    }
    Ok(json!({ "choices": [{ "message": message }] }))
}

/// Prompt tokens read per second, given the time to the first token; None without a count. Only
/// the tokens the engine read: a prompt the cache held is no reading (it gave 268 036 tok/s), and
/// too few new tokens time the first token, not the reading.
fn prefill_rate(read: u64, ms: u64) -> Option<f64> {
    (read >= PREFILL_MIN).then(|| read as f64 * 1000.0 / ms.max(1) as f64)
}
const PREFILL_MIN: u64 = 256;

/// A streamed tool-call piece as a caller's chunk; `n`: the calls so far (an index-less piece is
/// the last one's).
fn tool_piece(t: &Value, n: usize) -> Chunk {
    let s = |v: &Value| v.as_str().map(String::from);
    Chunk::Tool {
        index: t["index"].as_u64().map_or(n.saturating_sub(1) as u32, |i| i as u32),
        id: s(&t["id"]).filter(|x| !x.is_empty()),
        name: s(&t["function"]["name"]),
        arguments: s(&t["function"]["arguments"]),
    }
}

/// A streamed tool-call piece into its call: the first piece of index i brings id and name, the
/// rest bring more of the JSON arguments.
fn add_call(calls: &mut Vec<ToolCall>, t: &Value) {
    let i = t["index"].as_u64().map_or(calls.len(), |i| i as usize);
    if calls.len() <= i {
        let empty = ToolCall {
            id: String::new(),
            r#type: ToolType::Function,
            function: FunctionCall { name: String::new(), arguments: String::new() },
        };
        calls.resize(i + 1, empty);
    }
    let c = &mut calls[i];
    if let Some(id) = t["id"].as_str().filter(|s| !s.is_empty()) {
        c.id = id.into();
    }
    if let Some(n) = t["function"]["name"].as_str() {
        c.function.name += n;
    }
    if let Some(a) = t["function"]["arguments"].as_str() {
        c.function.arguments += a;
    }
}

/// Route to the model's engine. A streaming caller also gets every progress step as a chunk; blob
/// inputs become local files first and a remote caller's output files are published as blobs (a
/// local one reads the path — no second copy).
pub async fn run<B: BlobStore + Send + Sync + 'static>(ctx: RunCtx, blobs: Arc<B>) -> Result<Output, String> {
    if let Some(p) = names_a_path(&ctx.input).filter(|_| ctx.remote) {
        return Err(format!("{p}: a path on this machine — upload the file and name it blob:<id>"));
    }
    // the one param that is a path
    if ctx.remote && ctx.params.contains_key("gemma") {
        return Err("params gemma: a path on this machine — a remote app cannot name it".into());
    }
    let own = engine_for(ctx.model.runtime.as_str());
    let (store, i) = (blobs.clone(), ctx.input.clone());
    let input = tokio::task::spawn_blocking(move || local_input(&*store, paths::home(), &i))
        .await
        .map_err(|e| e.to_string())??;
    let (progress, chunk) = (ctx.progress.clone(), ctx.chunk.clone());
    let c = RunCtx {
        input,
        progress: Arc::new(move |p: Progress| {
            progress(p.clone());
            chunk(Chunk::Progress(p.p));
        }),
        ..ctx
    };
    let remote = c.remote;
    let out = match own {
        Some(e) => e.run(c).await?,
        None => open_ai(&c).await?,
    };
    match out {
        Output::Files { files } if remote => {
            let files =
                tokio::task::spawn_blocking(move || publish(&*blobs, files)).await.map_err(|e| e.to_string())??;
            Ok(Output::Files { files })
        }
        out => Ok(out),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_counts_only_what_was_read() {
        assert_eq!(prefill_rate(10_000, 2_000), Some(5_000.0));
        assert_eq!(prefill_rate(5, 10), None, "a cached prompt is no reading");
    }

    #[test]
    fn a_tool_piece_keeps_what_it_brings() {
        let first = json!({ "index": 1, "id": "c2", "type": "function", "function": { "name": "f", "arguments": "" } });
        let tool = |index, id: Option<&str>, name: Option<&str>, arguments: Option<&str>| Chunk::Tool {
            index,
            id: id.map(String::from),
            name: name.map(String::from),
            arguments: arguments.map(String::from),
        };
        assert_eq!(tool_piece(&first, 2), tool(1, Some("c2"), Some("f"), Some("")));
        let more = json!({ "function": { "arguments": "{\"a\":1}" } }); // no index: the last call's
        assert_eq!(tool_piece(&more, 2), tool(1, None, None, Some("{\"a\":1}")));
    }

    #[test]
    fn a_mid_stream_error_is_the_answers_failure() {
        let full = json!({ "error": { "code": 500, "message": "Context size has been exceeded." } });
        assert_eq!(stream_error(&full).as_deref(), Some("Context size has been exceeded."));
        assert_eq!(stream_error(&json!({ "error": "gone" })).as_deref(), Some("gone"));
        assert_eq!(stream_error(&json!({ "error": null, "choices": [] })), None);
        assert_eq!(stream_error(&json!({ "choices": [{ "delta": { "content": "x" } }] })), None);
    }

    #[test]
    fn a_remote_caller_names_no_path() {
        let i = |v: Value| serde_json::from_value::<Input>(v).unwrap();
        for v in [
            json!({ "audio": "/x/a.wav" }),
            json!({ "image": "a.png" }),
            json!({ "video": "file:///x" }),
            json!({ "voice": "/x/me.wav" }),
            json!({ "messages": [{ "role": "user", "content": "", "images": ["blob:ab", "/x/a.png"] }] }),
        ] {
            assert!(names_a_path(&i(v.clone())).is_some(), "{v}");
        }
        let fine = json!({ "audio": "blob:ab", "image": "data:image/png;base64,", "voice": "af_heart", "text": "/x",
            "messages": [{ "role": "user", "content": "/x", "images": ["https://x/a.png"] }] });
        assert_eq!(names_a_path(&i(fine)), None);
    }

    #[test]
    fn a_picture_is_a_regular_file() {
        assert!(read_image("/dev/zero").is_err());
        assert!(read_image("/").is_err());
        assert!(read_image(file!().rsplit('/').next().unwrap()).is_err(), "no such file");
    }

    #[test]
    fn tool_calls_assemble_from_pieces() {
        let mut calls = vec![];
        for t in [
            json!({ "index": 0, "id": "c1", "function": { "name": "get_", "arguments": "{\"a\"" } }),
            json!({ "index": 0, "function": { "name": "weather", "arguments": ":1}" } }),
            json!({ "index": 1, "id": "c2", "function": { "name": "x" } }),
        ] {
            add_call(&mut calls, &t);
        }
        assert_eq!(calls.len(), 2);
        assert_eq!((calls[0].id.as_str(), calls[0].function.name.as_str()), ("c1", "get_weather"));
        assert_eq!(calls[0].function.arguments, "{\"a\":1}");
        assert_eq!(calls[1].id, "c2");
        // no index: the next call
        add_call(&mut calls, &json!({ "id": "c3" }));
        assert_eq!(calls[2].id, "c3");
    }
}

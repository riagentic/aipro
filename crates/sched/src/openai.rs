//! The OpenAI-compatible address — OpenAI's chat request and reply shapes ↔ aipro's ask. For
//! programs that are not aio apps (coding agents, editors, scripts): they reach aipro's queue like
//! any app. Input is read leniently (unknown fields ignored); output is OpenAI's exact JSON.

use crate::js_string;
use crate::params::TEXT_PARAMS;
use aipro_contract::{Done, Input, Msg, Need, Output, Request, Role, Task, TaskId, ToolCall, ToolReply, V1};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::sync::LazyLock;

pub const OPENAI_PORT: u16 = 7844;

/// The models list: a task id serves with the user's default for it.
pub const OPENAI_TASKS: &[TaskId] = &[TaskId::TextChat, TaskId::TextCode, TaskId::TextReason, TaskId::VisionRead];

static NAME: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[a-z0-9][a-z0-9-]{0,31}$").expect("a valid pattern"));
static SECRET: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[a-f0-9-]{24,}$").expect("a valid pattern"));
static BEARER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)^Bearer\s+").expect("a valid pattern"));

/// Who asks: the API key, when it is an app name ("my-agent"); else "openai". aipro is local: the
/// key names, it does not guard. `auth`: the Authorization header.
pub fn who_of(auth: Option<&str>) -> String {
    let key = auth.map(|a| BEARER.replace(a, "").trim().to_string()).unwrap_or_default();
    // a real key sent by habit is a secret, not a name: it would be stored and shown
    let secret = key.starts_with("sk-") || SECRET.is_match(&key);
    if NAME.is_match(&key) && !secret { key } else { "openai".into() }
}

/// One OpenAI message → aipro's: "developer" is "system", an unknown role "user"; text parts join
/// with "\n", `image_url` parts become `images`. `Err`: its `tool_calls` are not OpenAI's shape.
pub fn msg_of(m: &Value) -> Result<Msg, String> {
    let content = m.get("content");
    let parts = content.and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default();
    let images: Vec<String> = parts
        .iter()
        .filter(|p| p.get("type").and_then(Value::as_str) == Some("image_url"))
        .filter_map(|p| p.get("image_url").and_then(|u| u.as_str().or_else(|| u.get("url")?.as_str())))
        .filter(|u| !u.is_empty())
        .map(String::from)
        .collect();
    // this address takes no key: a path here would let any caller read a file
    if images.iter().any(|u| !["data:", "http:", "https:"].iter().any(|s| u.starts_with(s))) {
        return Err("image_url takes a data:, http: or https: URL".into());
    }
    let role = match m.get("role").and_then(Value::as_str) {
        Some("developer") => "system",
        r => r.unwrap_or("user"),
    };
    let text = match content.and_then(Value::as_str) {
        Some(s) => s.to_string(),
        None => parts
            .iter()
            .filter(|p| p.get("type").and_then(Value::as_str) == Some("text"))
            .map(|p| js_string(p.get("text")))
            .collect::<Vec<_>>()
            .join("\n"),
    };
    let tool_calls = match m.get("tool_calls").filter(|t| !t.is_null()) {
        Some(t) => Vec::<ToolCall>::deserialize(t).map_err(|e| format!("tool_calls: {e}"))?,
        None => Vec::new(),
    };
    Ok(Msg {
        role: Role::ALL.iter().copied().find(|r| r.as_str() == role).unwrap_or(Role::User),
        content: text,
        images: (!images.is_empty()).then_some(images),
        tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
        tool_call_id: m.get("tool_call_id").and_then(Value::as_str).filter(|s| !s.is_empty()).map(String::from),
    })
}

/// `model`: a task id → that task; an aipro model id ("llama/…") → that model; anything else
/// ("gpt-4o", "default") → text.chat. A picture in the messages makes a chat a vision task.
pub fn need_of(model: Option<&str>, messages: &[Msg]) -> Need {
    let m = model.unwrap_or("");
    let seen = messages.iter().any(|x| x.images.as_ref().is_some_and(|i| !i.is_empty()));
    let task = |t| Some(Task::Id(t));
    if let Some(&t) = OPENAI_TASKS.iter().find(|t| t.as_str() == m) {
        let t = if seen && t == TaskId::TextChat { TaskId::VisionRead } else { t };
        return Need { task: task(t), ..Need::default() };
    }
    let t = if seen { TaskId::VisionRead } else { TaskId::TextChat };
    Need { task: task(t), model: m.contains('/').then(|| m.to_string()), ..Need::default() }
}

/// JS truthiness of a JSON value (absent = undefined).
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(_) => true,
    }
}

/// A chat completion request → aipro's ask: (need, request). Only [`TEXT_PARAMS`] pass;
/// `max_completion_tokens` stands in for `max_tokens`; an empty `tools` is dropped.
pub fn ask_of(body: &Value, id: &str) -> Result<(Need, Request), String> {
    let raw = body.get("messages").and_then(Value::as_array).filter(|m| !m.is_empty());
    let raw = raw.ok_or("messages: a non-empty list")?;
    let messages = raw.iter().map(msg_of).collect::<Result<Vec<_>, _>>().map_err(|e| format!("messages: {e}"))?;
    let mut params: Map<String, Value> =
        TEXT_PARAMS.iter().filter_map(|&k| Some((k.to_string(), body.get(k)?.clone()))).collect();
    if let Some(mct) = body.get("max_completion_tokens").filter(|_| !truthy(params.get("max_tokens"))) {
        params.insert("max_tokens".into(), mct.clone());
    }
    if params.get("tools").and_then(Value::as_array).is_some_and(Vec::is_empty) {
        params.remove("tools");
    }
    let need = need_of(body.get("model").and_then(Value::as_str), &messages);
    let input = Input { messages: Some(messages), ..Input::default() };
    Ok((need, Request { wait: None, v: V1, id: Some(id.into()), input, params: Some(params.into_iter().collect()) }))
}

/// aipro's value → text and tool calls (a tools ask answers both).
pub fn reply_of(value: &Value) -> ToolReply {
    match value {
        Value::String(s) => ToolReply { text: s.clone(), tool_calls: Vec::new() },
        v => ToolReply {
            text: js_string(v.get("text")),
            tool_calls: v.get("tool_calls").and_then(|t| Vec::deserialize(t).ok()).unwrap_or_default(),
        },
    }
}

/// A refusal (`kind`, `reason`) → its HTTP status and OpenAI's error body.
pub fn error_of(kind: &str, reason: &str) -> (u16, Value) {
    let status = match kind {
        "busy" => 503,
        "unsupported" => 400,
        _ => 500,
    };
    (status, json!({ "error": { "message": reason, "type": kind } }))
}

/// OpenAI's `chat.completion`, fields in its order.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Completion {
    pub id: String,
    pub object: &'static str,
    /// Seconds.
    pub created: u64,
    pub model: String,
    pub choices: Vec<Choice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Value>,
}

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Choice {
    pub index: u64,
    /// `{ role: "assistant", content, tool_calls? }`.
    pub message: Msg,
    /// "stop" · "tool_calls" · "length".
    pub finish_reason: &'static str,
}

/// A whole answer → OpenAI's chat.completion; `cut`: it stopped at its token limit.
pub fn completion_of(r: &Done, now: u64, cut: bool) -> Completion {
    let empty = json!("");
    let ToolReply { text, tool_calls } = reply_of(match &r.output {
        Output::Value { value } => value,
        Output::Files { .. } => &empty,
    });
    let finish_reason = finish_of(cut, !tool_calls.is_empty());
    let message = Msg {
        role: Role::Assistant,
        content: text,
        images: None,
        tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
        tool_call_id: None,
    };
    Completion {
        id: format!("chatcmpl-{}", r.id),
        object: "chat.completion",
        created: now / 1000,
        model: r.served.model.clone(),
        choices: vec![Choice { index: 0, message, finish_reason }],
        usage: None,
    }
}

/// OpenAI's `finish_reason`: a cut answer says so even with tool calls (their JSON may be cut).
pub fn finish_of(cut: bool, tools: bool) -> &'static str {
    match (cut, tools) {
        (true, _) => "length",
        (_, true) => "tool_calls",
        _ => "stop",
    }
}

/// OpenAI's `usage`.
pub fn usage_of(prompt: u64, completion: u64) -> Value {
    json!({ "prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion })
}

/// The streamed usage line OpenAI sends last when asked (`stream_options.include_usage`): no
/// choices, the usage.
pub fn usage_sse(id: &str, model: &str, now: u64, prompt: u64, completion: u64) -> String {
    let c = json!({
        "id": format!("chatcmpl-{id}"),
        "object": "chat.completion.chunk",
        "created": now / 1000,
        "model": model,
        "choices": [],
        "usage": usage_of(prompt, completion),
    });
    format!("data: {c}\n\n")
}

/// One streamed tool-call piece as OpenAI's delta.
pub fn tool_delta(index: u32, id: Option<&str>, name: Option<&str>, arguments: Option<&str>) -> Value {
    let mut f = Map::new();
    if let Some(n) = name {
        f.insert("name".into(), json!(n));
    }
    if let Some(a) = arguments {
        f.insert("arguments".into(), json!(a));
    }
    let mut t = json!({ "index": index, "function": f });
    if let Some(id) = id {
        t["id"] = json!(id);
        t["type"] = json!("function");
    }
    json!({ "tool_calls": [t] })
}

#[derive(Serialize)]
struct Chunk<'a> {
    id: String,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [ChunkChoice<'a>; 1],
}

#[derive(Serialize)]
struct ChunkChoice<'a> {
    index: u64,
    delta: &'a Value,
    finish_reason: Option<&'a str>,
}

/// One streamed piece, as an SSE line (OpenAI's chat.completion.chunk). `finish`: TS default null.
pub fn sse_of(id: &str, model: &str, now: u64, delta: &Value, finish: Option<&str>) -> String {
    let c = Chunk {
        id: format!("chatcmpl-{id}"),
        object: "chat.completion.chunk",
        created: now / 1000,
        model,
        choices: [ChunkChoice { index: 0, delta, finish_reason: finish }],
    };
    format!("data: {}\n\n", serde_json::to_string(&c).expect("plain JSON serializes"))
}

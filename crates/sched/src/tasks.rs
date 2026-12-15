//! Text-family tasks → one OpenAI-compatible call, and reply → stable output (a task returns the
//! same shape whatever model serves it).

use crate::js_string;
use aipro_contract::{Cap, Input, Msg, Role};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;

pub const CHAT_PATH: &str = "/v1/chat/completions";

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    /// Always [`CHAT_PATH`].
    pub path: &'static str,
    pub body: Map<String, Value>,
}

fn msg(role: Role, content: String, images: Option<Vec<String>>) -> Msg {
    Msg { role, content, images, tool_calls: None, tool_call_id: None }
}

/// The value, or `what` when it is absent or empty.
fn need(v: Option<&String>, what: &str) -> Result<String, String> {
    v.filter(|v| !v.is_empty()).cloned().ok_or_else(|| what.into())
}

fn messages(task: Cap, i: &Input) -> Result<Vec<Msg>, String> {
    let user = |content, images| msg(Role::User, content, images);
    Ok(match task {
        Cap::Text => match &i.messages {
            Some(ms) => ms.clone(),
            None => vec![user(
                need(i.text.as_ref().or(i.prompt.as_ref()), r#""text" takes { messages } or { text }"#)?,
                None,
            )],
        },
        Cap::Vision => match &i.messages {
            Some(ms) => ms.clone(),
            None => {
                let image = need(i.image.as_ref(), r#""vision" takes { image, text? } or { messages }"#)?;
                vec![user(i.text.clone().unwrap_or_else(|| "Describe this image.".into()), Some(vec![image]))]
            }
        },
        // One user turn, no system prompt: the form translation models are trained on (Hy-MT2's
        // own wording); chat models follow it as well.
        Cap::Translate => {
            let from = i.from.as_ref().filter(|f| !f.is_empty()).map(|f| format!("from {f} ")).unwrap_or_default();
            let to = need(i.to.as_ref(), r#""translate" needs { to: "<language>" }"#)?;
            let text = need(i.text.as_ref(), r#""translate" takes { text, to }"#)?;
            vec![user(
                format!(
                    "Translate the following text {from}into {to}. Note that you should only output the translated result without any additional explanation:\n\n{text}"
                ),
                None,
            )]
        }
        Cap::Classify => {
            let labels = i.labels.as_ref().filter(|l| !l.is_empty()).ok_or(r#""classify" needs { labels: [...] }"#)?;
            let sys = format!("Classify the user's text. Reply with exactly one of: {}.", labels.join(", "));
            let text = need(i.text.as_ref(), r#""classify" takes { text, labels }"#)?;
            vec![msg(Role::System, sys, None), user(text, None)]
        }
        _ => return Err(format!(r#""{}" is not a text task"#, task.as_str())),
    })
}

fn to_open_ai(m: &Msg) -> Value {
    let mut o = Map::new();
    o.insert("role".into(), json!(m.role));
    o.insert(
        "content".into(),
        match m.images.as_deref().filter(|x| !x.is_empty()) {
            Some(images) => {
                let text = json!({ "type": "text", "text": m.content });
                let urls = images.iter().map(|url| json!({ "type": "image_url", "image_url": { "url": url } }));
                Value::Array(std::iter::once(text).chain(urls).collect())
            }
            None => json!(m.content),
        },
    );
    if let Some(tc) = m.tool_calls.as_ref().filter(|x| !x.is_empty()) {
        o.insert("tool_calls".into(), json!(tc));
    }
    if let Some(id) = m.tool_call_id.as_ref().filter(|x| !x.is_empty()) {
        o.insert("tool_call_id".into(), json!(id));
    }
    Value::Object(o)
}

fn mime_of(p: &str) -> &'static str {
    let p = p.to_ascii_lowercase();
    if p.ends_with(".png") {
        "image/png"
    } else if p.ends_with(".webp") {
        "image/webp"
    } else {
        "image/jpeg"
    }
}

/// Standard base64 with padding (JS `Uint8Array.toBase64()`).
fn base64(b: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(b.len().div_ceil(3) * 4);
    for c in b.chunks(3) {
        let n = c.iter().enumerate().fold(0u32, |n, (i, &x)| n | u32::from(x) << (16 - 8 * i));
        for i in 0..4 {
            s.push(if i <= c.len() { A[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    s
}

/// `ms` with only its newest `n` images: an older one goes, its message saying so (a model that
/// reads at most `n` a request refuses the whole request otherwise).
pub fn newest_images(ms: &[Msg], n: usize) -> Vec<Msg> {
    let mut left = n;
    let mut out: Vec<Msg> = ms
        .iter()
        .rev()
        .map(|m| {
            let Some(images) = m.images.as_ref().filter(|x| !x.is_empty()) else { return m.clone() };
            let keep = images.len().min(left);
            left -= keep;
            if keep == images.len() {
                return m.clone();
            }
            let gone = images.len() - keep;
            let note = format!(
                "[{gone} earlier image{} left out: the model reads at most {n} a request]",
                if gone > 1 { "s" } else { "" }
            );
            let content = if m.content.is_empty() { note } else { format!("{}\n{note}", m.content) };
            let images = images[gone..].to_vec(); // its last ones: the newest
            Msg { content, images: (!images.is_empty()).then_some(images), ..m.clone() }
        })
        .collect();
    out.reverse();
    out
}

/// Local image paths → data URLs (a runtime can't read our paths); `read` reads a file.
pub fn inline_images<E>(ms: &[Msg], read: impl Fn(&str) -> Result<Vec<u8>, E>) -> Result<Vec<Msg>, E> {
    ms.iter()
        .map(|m| {
            let Some(images) = m.images.as_ref().filter(|x| !x.is_empty()) else { return Ok(m.clone()) };
            let images = images
                .iter()
                .map(|p| {
                    let url = p.starts_with("data:") || p.starts_with("http:") || p.starts_with("https:");
                    Ok(if url { p.clone() } else { format!("data:{};base64,{}", mime_of(p), base64(&read(p)?)) })
                })
                .collect::<Result<_, E>>()?;
            Ok(Msg { images: Some(images), ..m.clone() })
        })
        .collect()
}

/// The call for `task` on `model`. Fixed-shape tasks need no reasoning trace: thinking models
/// answer in seconds instead of minutes (and vision models spend a small max_tokens on thinking,
/// then answer empty). An app may still ask. OpenAI's `{ type: "json_object" }` goes out as a
/// schema: llama-server enforces a schema but answers plain text to json_object (measured — a
/// draft then broke off mid-object, or ran on for 53,000 characters). `Err`: what the input lacks.
pub fn to_call(task: Cap, model: &str, input: &Input, params: &BTreeMap<String, Value>) -> Result<Call, String> {
    let mut body = Map::new();
    if matches!(task, Cap::Translate | Cap::Classify | Cap::Vision) {
        body.insert("reasoning_effort".into(), json!("none"));
    }
    body.extend(params.iter().map(|(k, v)| (k.clone(), v.clone())));
    if params.get("response_format").and_then(|rf| rf.get("type")) == Some(&json!("json_object")) {
        body.insert(
            "response_format".into(),
            json!({ "type": "json_schema", "json_schema": { "name": "object", "schema": { "type": "object" } } }),
        );
    }
    body.insert("model".into(), json!(model));
    body.insert("stream".into(), json!(false));
    body.insert("messages".into(), messages(task, input)?.iter().map(to_open_ai).collect());
    Ok(Call { path: CHAT_PATH, body })
}

/// text tasks → string · classify → `{ label, raw }` · asked with tools → `{ text, tool_calls }`
/// (a [`aipro_contract::ToolReply`], tool calls passed through as the model wrote them).
pub fn from_reply(task: Cap, input: &Input, reply: &Value, tools: bool) -> Value {
    let choice = reply.get("choices").and_then(Value::as_array).and_then(|c| c.first());
    let msg = choice.and_then(|c| c.get("message")).filter(|m| !m.is_null());
    let text = js_string(msg.and_then(|m| m.get("content"))).trim().to_string();
    if tools {
        let calls = msg.and_then(|m| m.get("tool_calls")).filter(|t| !t.is_null()).cloned().unwrap_or(json!([]));
        return json!({ "text": text, "tool_calls": calls });
    }
    if task == Cap::Classify {
        let low = text.to_lowercase();
        let label = input.labels.iter().flatten().find(|l| low.contains(&l.to_lowercase()));
        return json!({ "label": label, "raw": text });
    }
    json!(text)
}

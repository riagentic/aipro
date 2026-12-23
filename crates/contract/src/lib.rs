//! aipro's caller contract, wire-exact with `peer-types.ts` (published to callers as [`PEER_TYPES`]).
//! Wire version: `v = 1`. Numbers serialize as JS does (`1`, not `1.0`); maps keep a sorted key order.
//!
//! The `broker` cell, as a caller sees it (`who` = the caller's appId; must match when aipro can prove it):
//! - `capabilities() -> Vec<Capability>`: what this machine can serve — ask before showing an AI feature.
//! - `models(task?) -> Vec<ModelInfo>`: the models this machine can run, for one task or all.
//! - `ask(who, Need, Request, Priority?) -> Response`: one call, whole job: pick → run → release.
//! - `connect(who, Need, Priority?) -> Grant`: hold a model across runs; beat every [`BEAT_MS`] or it lapses after [`LEASE_TTL_MS`].
//! - `open(who, Pipeline, Priority?) -> SessionGrant`: hold several models together, all or nothing; pinned while it lives.
//! - `beatSession(id) -> bool` · `close(id) -> bool`: beat / let go a whole session, its leases with it.
//! - `run(leaseId, Request) -> Response` · `beat(leaseId) -> bool` · `release(leaseId)`.
//! - `cancel(reqId) -> bool`: stop a running request by its `Request::id`.
//! - `pause(reqId, on) -> bool`: hold a media request between sampler steps (model stays loaded); false: nothing to hold.
//! - `tokens(model, prompt) -> TokenCount`: how much of `prompt` a media model reads (no model loads).
//! - `download(model) -> bool`: fetch a model ahead of first use (stream it for progress); false: already here.
//! - `loras() -> Vec<LoraFile>` · `addLora(source) -> LoraFile` (a .safetensors URL or "owner/repo:file.safetensors") ·
//!   `removeLora(name) -> bool`. Pass one as `params.loras: [{ name, strength? }]`.
//!
//! Streaming `ask` / `run` yields [`Chunk`]s; the full [`Response`] still arrives as the result.

use serde::de::{self, DeserializeOwned, Deserializer};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;
use std::collections::BTreeMap;

/// The original `peer-types.ts`, served to callers (`am peer aipro --types`).
pub const PEER_TYPES: &str = include_str!("../peer-types.ts");

/// Wire version.
pub const V: u64 = 1;
/// A lease lapses this long after its last beat.
pub const LEASE_TTL_MS: u64 = 30_000;
/// Beat a lease / session this often.
pub const BEAT_MS: u64 = 10_000;

/// A string-literal union: an enum with exact wire names, `ALL` (declaration order) and `as_str`.
macro_rules! str_enum {
    ($(#[$m:meta])* $name:ident { $($(#[$vm:meta])* $v:ident = $s:literal,)+ }) => {
        $(#[$m])*
        #[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum $name { $($(#[$vm])* #[serde(rename = $s)] $v,)+ }
        impl $name {
            pub const ALL: &[Self] = &[$(Self::$v),+];
            pub const fn as_str(self) -> &'static str {
                match self { $(Self::$v => $s,)+ }
            }
        }
    };
}

/// A single-value literal type (`v: 1`, `ok: false`): writes that value, accepts only it.
macro_rules! literal {
    ($($(#[$m:meta])* $name:ident: $t:ty = $val:expr;)+) => {$(
        $(#[$m])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct $name;
        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                $val.serialize(s)
            }
        }
        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                match <$t>::deserialize(d)? {
                    x if x == $val => Ok($name),
                    x => Err(de::Error::custom(format_args!("expected {}, got {x}", $val))),
                }
            }
        }
    )+};
}

literal! {
    /// `v: 1`.
    V1: u64 = V;
    /// `ok: true`.
    True: bool = true;
    /// `ok: false`.
    False: bool = false;
}

/// f64 as JSON.stringify writes it: whole values without `.0`.
pub mod js {
    use serde::{Serialize, Serializer};

    struct Num(f64);
    impl Serialize for Num {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            let x = self.0;
            if x.fract() == 0.0 && x.abs() < 9_007_199_254_740_992.0 {
                s.serialize_i64(x as i64)
            } else {
                s.serialize_f64(x)
            }
        }
    }
    pub fn num<S: Serializer>(x: &f64, s: S) -> Result<S::Ok, S::Error> {
        Num(*x).serialize(s)
    }
    pub fn opt<S: Serializer>(x: &Option<f64>, s: S) -> Result<S::Ok, S::Error> {
        x.map(Num).serialize(s)
    }
    pub fn nums<S: Serializer>(x: &Option<Vec<f64>>, s: S) -> Result<S::Ok, S::Error> {
        x.as_ref().map(|v| v.iter().map(|&x| Num(x)).collect::<Vec<_>>()).serialize(s)
    }
}

str_enum! {
    /// What an app asks for: one task = one input shape = one default model. `<group>.<action>`;
    /// the group is only for display.
    TaskId {
        /// messages / prompt → text: write · fix · reply · summarize · extract
        TextChat = "text.chat",
        /// text → text in another language
        TextTranslate = "text.translate",
        /// text + labels → label (+ scores)
        TextClassify = "text.classify",
        /// messages → code (agentic coding: tools, long context)
        TextCode = "text.code",
        /// messages → a worked answer (expert reasoning)
        TextReason = "text.reason",
        /// image (+ question) → text: caption · OCR · Q&A
        VisionRead = "vision.read",
        /// prompt → image
        ImageGenerate = "image.generate",
        /// image + prompt → that image changed
        ImageEdit = "image.edit",
        /// black-and-white image → colour image
        ImageColorize = "image.colorize",
        /// image → the same image, bigger and sharper
        ImageUpscale = "image.upscale",
        /// a picture of one thing → a textured 3D model of it
        ImageMesh = "image.mesh",
        /// prompt → video
        VideoGenerate = "video.generate",
        /// image (+ prompt) → video that starts from it
        VideoAnimate = "video.animate",
        /// face image + spoken audio → that face speaking
        VideoTalk = "video.talk",
        /// black-and-white video → colour video
        VideoColorize = "video.colorize",
        /// video → the same video, bigger and sharper
        VideoUpscale = "video.upscale",
        /// video → the same video, smoother (more frames)
        VideoInterpolate = "video.interpolate",
        /// audio → text
        SpeechTranscribe = "speech.transcribe",
        /// text → voice
        SpeechSay = "speech.say",
        /// text + a short recording → speech in that voice
        SpeechClone = "speech.clone",
        /// a recording + a voice sample → the same words in that voice
        SpeechConvert = "speech.convert",
        /// prompt (+ lyrics) → music
        AudioMusic = "audio.music",
        /// prompt / video → sound effects · ambience
        AudioEffects = "audio.effects",
        /// numbers over time → the next ones, with a range
        DataForecast = "data.forecast",
    }
}

str_enum! {
    /// What an engine can do — the older, coarser task names, still accepted: each serves as its
    /// own task with any model of that kind.
    Cap {
        Text = "text",
        Translate = "translate",
        Vision = "vision",
        Transcribe = "transcribe",
        Classify = "classify",
        Image = "image",
        Video = "video",
        Speech = "speech",
        Audio = "audio",
        Music = "music",
        Colorize = "colorize",
        Upscale = "upscale",
        Interpolate = "interpolate",
        Mesh = "mesh",
        Convert = "convert",
        Forecast = "forecast",
    }
}

/// `TaskId | Cap`: the wire value is the bare string.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(untagged, expecting = "a task: a TaskId or a Cap")]
pub enum Task {
    Id(TaskId),
    Cap(Cap),
}

str_enum! { Quality { Low = "low", Normal = "normal", Best = "best", } }
str_enum! { Priority { Interactive = "interactive", Background = "background", } }

/// What an app asks for, by `task` and/or `model`:
/// - task only → aipro picks the model for that quality (default best: models are shared, so less GPU memory)
/// - model → preferred; falls back to `task` when it can't serve it. An id from `models()`, or any Hugging Face
///   model this machine can run: "hf:owner/repo" (its Q4_K_M GGUF), "hf:owner/repo:Q8_0", "hf:owner/repo/file.gguf"
///   — downloaded on first use
/// - model + strict → exactly that model, or a refusal
/// - paid → paid cloud AI may serve it (costs money, data leaves the machine); never unless asked
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct Need {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task: Option<Task>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality: Option<Quality>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paid: Option<bool>,
    /// speech: the language you will speak ("cs", "en" …) — only models that speak it qualify.
    /// `ask` takes it from `input.lang` when absent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lang: Option<String>,
    /// image: you will pass `input.image` to change it — only models that edit qualify.
    /// `ask` sets it when the input has an image.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edit: Option<bool>,
}

str_enum! {
    /// Why aipro chose the model — for the app's own UI and logs.
    Why { Asked = "asked", Pinned = "pinned", Shared = "shared", Quality = "quality", Fallback = "fallback", }
}

/// What serves a lease / served a result — everything an app may report.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Served {
    /// Stable id, e.g. "ollama/qwen3:1.7b".
    pub model: String,
    pub name: String,
    /// ollama · lmstudio · llama · whisper · speech · music · media
    pub engine: String,
    pub task: Task,
    pub why: Why,
    /// E.g. the fallback reason, or "asked best; the best here is normal".
    pub note: String,
    /// The quality this model reaches for the task.
    pub tier: Quality,
    /// A paid cloud service served it.
    pub paid: bool,
    /// false = cold start (loading takes time).
    pub loaded: bool,
    pub size_b: u64,
    pub params: String,
    pub quant: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Lease {
    pub id: String,
    pub app: String,
    pub need: Need,
    pub task: Task,
    pub model: String,
    pub served: Served,
    pub priority: Priority,
    pub at: u64,
    pub beat: u64,
}

/// `{ v: 1, ok: true, ...T } | Declined`, told apart by `ok`.
#[derive(Clone, Debug, PartialEq)]
pub enum Reply<T> {
    Ok(T),
    Declined(Declined),
}

#[derive(Serialize, Deserialize)]
struct Wire<T> {
    v: V1,
    ok: True,
    #[serde(flatten)]
    body: T,
}

impl<T: Serialize> Serialize for Reply<T> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Reply::Ok(body) => Wire { v: V1, ok: True, body }.serialize(s),
            Reply::Declined(d) => d.serialize(s),
        }
    }
}

impl<'de, T: DeserializeOwned> Deserialize<'de> for Reply<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let v = Value::deserialize(d)?;
        let r = if v.get("ok") == Some(&Value::Bool(true)) {
            serde_json::from_value::<Wire<T>>(v).map(|w| Reply::Ok(w.body))
        } else {
            serde_json::from_value(v).map(Reply::Declined)
        };
        r.map_err(de::Error::custom)
    }
}

/// `connect`'s answer: `lease.served` says what will serve it; `served.loaded == false` = cold start.
pub type Grant = Reply<Granted>;
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Granted {
    pub lease: Lease,
}

str_enum! { Preset { Voice = "voice", } }

/// A set of models that must be resident AT THE SAME TIME — voice-to-voice, or any job whose stages
/// cannot survive a swap between them. Opened all at once: every stage gets a model, or nothing is
/// held and you get the reason. While the session lives its models are pinned — never freed to load
/// anything else (unlike independent `connect`s, which may be swapped out).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(untagged, expecting = "a pipeline: { preset: \"voice\", lang?, quality? } or { needs: [...] }")]
pub enum Pipeline {
    /// Name the stages yourself, in order (wins over `preset` when both are given, as in TS).
    Needs { needs: Vec<Need> },
    /// transcribe + chat + say (one need each); `lang` and `quality` apply to the stages that take them.
    Preset {
        preset: Preset,
        #[serde(skip_serializing_if = "Option::is_none")]
        lang: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        quality: Option<Quality>,
    },
}

/// A live set of leases held together. Beat it (or each lease) every [`BEAT_MS`]; it lapses with its
/// leases. `leases[i]` is the i-th stage — `run(lease.id, req)` on each in turn.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Session {
    pub id: String,
    pub app: String,
    /// Which preset opened it, when one did.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset: Option<Preset>,
    /// One per stage, in the order asked.
    pub leases: Vec<Lease>,
    pub at: u64,
    /// GPU memory the set keeps while resident (CPU stages count 0) — reserved for it when it opened.
    pub need_b: u64,
}

/// `open`'s answer.
pub type SessionGrant = Reply<Opened>;
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Opened {
    pub session: Session,
}

str_enum! { DeclineKind { Busy = "busy", Unsupported = "unsupported", Failed = "failed", } }

/// A refusal: `{ v: 1, ok: false, kind, reason, retryAfterMs?, canQueue? }`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Declined {
    pub v: V1,
    pub ok: False,
    pub kind: DeclineKind,
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry_after_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub can_queue: Option<bool>,
}

str_enum! { ToolType { Function = "function", } }

/// A tool the model asked to run (OpenAI's shape): `arguments` is JSON.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub r#type: ToolType,
    pub function: FunctionCall,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

str_enum! { Role { System = "system", User = "user", Assistant = "assistant", Tool = "tool", } }

/// One turn. With tools: the assistant turn that asked carries `tool_calls`; each answer is a
/// "tool" turn naming its `tool_call_id`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Msg {
    pub role: Role,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub images: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

/// A transcribed word. Seconds; `p`: whisper's confidence in the word, 0..1.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Word {
    pub word: String,
    #[serde(serialize_with = "js::num")]
    pub start: f64,
    #[serde(serialize_with = "js::num")]
    pub end: f64,
    #[serde(serialize_with = "js::num")]
    pub p: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Segment {
    #[serde(serialize_with = "js::num")]
    pub start: f64,
    #[serde(serialize_with = "js::num")]
    pub end: f64,
    pub text: String,
    pub words: Vec<Word>,
}

/// speech.transcribe's value. With `translate: true`, `text` and each segment's `text` are English;
/// `words` stay as spoken.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Transcript {
    pub text: String,
    pub lang: String,
    pub segments: Vec<Segment>,
}

/// A text task asked with `params.tools`: the reply text, and the tools the model wants run
/// (empty: it answered).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ToolReply {
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
}

/// Task input — one flat object; each task reads the fields it needs. Paths are local files
/// (aipro and the app share the machine).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct Input {
    /// text.* (as a prompt) · speech.say · speech.clone
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// text.chat · text.code · text.reason · vision.read
    #[serde(skip_serializing_if = "Option::is_none")]
    pub messages: Option<Vec<Msg>>,
    /// text.translate: target language
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to: Option<String>,
    /// text.translate: source language (optional)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    /// text.classify
    #[serde(skip_serializing_if = "Option::is_none")]
    pub labels: Option<Vec<String>>,
    /// image.* · video.* · audio.*
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// image.* · video.* · audio.effects: what to keep out
    #[serde(skip_serializing_if = "Option::is_none")]
    pub negative: Option<String>,
    /// vision.read · image.edit · image.colorize · image.upscale · image.mesh · video.animate (first frame) ·
    /// video.talk (the face)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    /// speech.transcribe · speech.convert (what is said) · video.talk (the spoken line)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<String>,
    /// video.colorize · video.upscale · video.interpolate · audio.effects (sound for this clip)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub video: Option<String>,
    /// audio.music
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lyrics: Option<String>,
    /// speech.say: a voice name · speech.clone · speech.convert: a short recording to imitate
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
    /// speech.*: language ("cs", "en" …); transcribe guesses when absent
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lang: Option<String>,
    /// data.forecast: past values, oldest first, evenly spaced
    #[serde(skip_serializing_if = "Option::is_none", serialize_with = "js::nums")]
    pub series: Option<Vec<f64>>,
    /// data.forecast: how many next values (default 12)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub horizon: Option<u64>,
}

/// A task request. `id`: the caller's own request id — watch its progress, cancel it.
/// `params`: model settings (steps, seed, size…) passed through unread.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Request {
    /// ms aipro may hold the request while there is no room (shows as queued; served in priority
    /// order). Absent: up to the user's queue limit (Settings, 24 h by default); 0: answer busy at
    /// once. Needs a call timeout ≥ this (peer ackTimeoutMs: 0) — or cancel(id) to stop.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wait: Option<u64>,
    pub v: V1,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub input: Input,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params: Option<BTreeMap<String, Value>>,
}

str_enum! {
    Status {
        Queued = "queued",
        Active = "active",
        Done = "done",
        Failed = "failed",
        Cancelled = "cancelled",
        Refused = "refused",
    }
}

/// One unit of work, as aipro and the monitoring UI see it. Metadata only.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Req {
    pub id: String,
    pub app: String,
    /// `null` on the wire when none.
    pub task: Option<Task>,
    pub model: String,
    pub status: Status,
    /// 0..1, -1 = unknown.
    #[serde(serialize_with = "js::num")]
    pub pct: f64,
    /// load · run · encode … (engine words)
    pub phase: String,
    /// Reason for refused/failed, else progress text.
    pub note: String,
    /// Speed now (live), 0 = unknown.
    #[serde(serialize_with = "js::num")]
    pub rate: f64,
    /// Average speed so far / for the whole request, 0 = unknown.
    #[serde(serialize_with = "js::num")]
    pub avg: f64,
    /// tok/s · ×realtime · s/image · s/video-s · texts/s
    pub unit: String,
    pub at: u64,
    pub end: u64,
    /// Queue order the user set (Requests tab): higher starts first.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boost: Option<i64>,
    /// When it started running (its run time = end - ran).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ran: Option<u64>,
    /// The app's: interactive or background.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub priority: Option<Priority>,
    /// The TS aipro kept a media run's last progress on its row (the step of `steps`, the mode):
    /// read and written back as it was, so its saved rows load and a rollback finds them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<Mode>,
    #[serde(rename = "modeDetail", skip_serializing_if = "Option::is_none")]
    pub mode_detail: Option<String>,
    /// A text run's prompt reading speed, tok/s (its prompt over the time to its first token).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill: Option<f64>,
}

/// A file aipro wrote (in ~/.aipro/outputs) — the app copies or moves it.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct File {
    /// On aipro's machine (~/.aipro/outputs).
    pub path: String,
    pub mime: String,
    /// Remote callers (the door): the bytes, `peer.blob(blob)`; "" locally — read `path`.
    pub blob: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta: Option<BTreeMap<String, Value>>,
}

/// What a streamed `ask` / `run` yields while it works; the full `Response` still arrives as the result.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Chunk {
    /// Generated text, as it comes.
    Delta {
        text: String,
    },
    Progress(Progress),
    /// The model's thinking, as it comes (OpenAI's `reasoning_content`).
    Reasoning {
        text: String,
    },
    /// A piece of a tool call, as it comes: the first piece of `index` brings `id` and `name`,
    /// the rest more of its JSON `arguments`.
    Tool {
        index: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        arguments: Option<String>,
    },
    /// The tokens it took, once, at the end.
    Usage {
        prompt: u64,
        completion: u64,
    },
    /// The answer stopped at its token limit, unfinished (OpenAI's `finish_reason: "length"`).
    Length,
}

impl Chunk {
    /// The kinds every caller has always known (`delta`, `progress`): the rest go only to
    /// callers that ask for them (the OpenAI address).
    pub fn classic(&self) -> bool {
        matches!(self, Chunk::Delta { .. } | Chunk::Progress(_))
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    /// 0..1, -1 = unknown.
    #[serde(skip_serializing_if = "Option::is_none", serialize_with = "js::opt")]
    pub pct: Option<f64>,
    /// install · download · load · run · generate …
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phase: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// Speed now, in `unit`.
    #[serde(skip_serializing_if = "Option::is_none", serialize_with = "js::opt")]
    pub rate: Option<f64>,
    /// Speed so far.
    #[serde(skip_serializing_if = "Option::is_none", serialize_with = "js::opt")]
    pub avg: Option<f64>,
    /// tok/s · texts/s · ×realtime
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// media: the sampler's own step, of `steps` (all passes).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps: Option<u64>,
    /// media: where the work runs, as the engine placed it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<Mode>,
    /// E.g. "2 cards", "layer by layer from RAM".
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode_detail: Option<String>,
    /// Text: how fast the prompt was read, tok/s.
    #[serde(skip_serializing_if = "Option::is_none", serialize_with = "js::opt")]
    pub prefill: Option<f64>,
}

str_enum! {
    /// Where a media job runs, fastest first: every weight on the GPUs; weights in RAM streamed to a
    /// GPU; no GPU at all.
    Mode { Vram = "vram", Hybrid = "hybrid", Ram = "ram", }
}

/// text / labels → value · images, audio, video → files.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Output {
    Value { value: Value },
    Files { files: Vec<File> },
}

/// `ask` / `run`'s answer.
pub type Response = Reply<Done>;
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Done {
    pub id: String,
    pub served: Served,
    pub output: Output,
    pub ms: u64,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Capability {
    /// Every task id, then the older names.
    pub task: Task,
    /// "Talking head"
    pub label: String,
    /// "face + voice → video"
    pub about: String,
    /// The input it reads (task ids only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub takes: Option<String>,
    /// The output it gives (task ids only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gives: Option<String>,
    pub qualities: Vec<Quality>,
    /// A model on this machine can serve it — not "aipro has room now": a request may still wait its
    /// turn. aipro is up when `peer()` connects; show "offline" only then.
    pub now: bool,
    pub paid_only: bool,
    /// The model a plain `{ task, quality }` gets now, per quality.
    pub defaults: BTreeMap<Quality, String>,
}

str_enum! { ModelState { Loaded = "loaded", OnDisk = "on disk", Download = "download", } }

/// A model this machine can run (`models()`): the default first, then those on disk, then those
/// aipro would download.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ModelInfo {
    /// What `need.model` takes.
    pub id: String,
    pub name: String,
    pub engine: String,
    pub tasks: Vec<TaskId>,
    /// The quality it reaches per task.
    pub tiers: BTreeMap<TaskId, Quality>,
    /// A plain `{ task }` gets this model now.
    pub default_for: Vec<TaskId>,
    pub state: ModelState,
    /// On disk, or to download.
    pub size_b: u64,
    /// GPU memory (+ RAM) while loaded; 0 = runs on the CPU.
    pub need_b: u64,
    pub params: String,
    pub quant: String,
    /// Languages it speaks (speech); absent = any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub langs: Option<Vec<String>>,
    /// image: also changes a given image.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edits: Option<bool>,
    /// Set when it limits use, e.g. "… — non-commercial".
    #[serde(skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// media: what it renders — sizes, steps, clip length …
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec: Option<ModelFacts>,
    /// Never picked for a plain task: ask for it by id.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub by_name: Option<bool>,
    /// Its context in tokens, prompt and answer together: loaded, what it was started with; else
    /// what it would start with. Absent: its engine does not say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ctx: Option<u64>,
}

/// `tokens()`'s answer: `limit` 0 = the model states none.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct TokenCount {
    pub count: u64,
    pub limit: u64,
}

str_enum! { LoraRole { Image = "image", Video = "video", } }

/// A LoRA file in aipro's store.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LoraFile {
    /// What `params.loras[].name` takes.
    pub name: String,
    pub size_b: u64,
    /// The architecture it was trained on; `null` = unknown.
    pub family: Option<String>,
    /// That architecture, for people ("SDXL / Pony").
    pub label: String,
    /// What its trainer called it ("" if nothing).
    pub title: String,
    pub role: LoraRole,
    /// The media models it attaches to.
    pub models: Vec<String>,
    /// A distillation LoRA: the steps it runs at (CFG off).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps: Option<u64>,
}

str_enum! { ModelKind { T2i = "t2i", I2v = "i2v", Audio = "audio", Speech = "speech", } }

str_enum! {
    /// The architecture a single-file checkpoint turns out to be. A LoRA attaches to an
    /// architecture, never to a filename.
    CheckpointFamily {
        Sd15 = "sd15",
        Sd21 = "sd21",
        Sdxl = "sdxl",
        Sd3 = "sd3",
        Flux = "flux",
        Ltx = "ltx",
        Ltx2 = "ltx2",
        Unknown = "unknown",
    }
}

str_enum! {
    /// Who renders a media model: absent = diffusers in the engine's own process.
    Backend {
        /// A private ComfyUI server started on demand (models diffusers cannot run yet);
        /// `pipeline` then names the ComfyUI workflow.
        Comfy = "comfy",
    }
}

str_enum! {
    /// How the weights are STORED in the repo (download and disk, not VRAM: everything runs as fp8).
    Precision { Fp32 = "fp32", Bf16 = "bf16", Fp8 = "fp8", Nvfp4 = "nvfp4", Mixed = "mixed", }
}

str_enum! {
    /// The job a model does in a pipeline.
    ModelRole {
        Image = "image",
        Video = "video",
        Talk = "talk",
        Voice = "voice",
        Ambience = "ambience",
        Upscale = "upscale",
        Interpolate = "interpolate",
        Mesh = "mesh",
    }
}

/// A downloadable, runnable media model (`ModelInfo::spec`). Pure data.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ModelSpec {
    pub id: String,
    pub kind: ModelKind,
    pub name: String,
    /// Hugging Face repo id — the single source of weights.
    pub repo: String,
    /// Pinned revision; never `main`, so a repo edit cannot change a build.
    pub revision: String,
    /// diffusers pipeline class the engine instantiates (ComfyUI workflow for `backend: comfy`).
    pub pipeline: String,
    /// Absolute path to a user-dropped single-file checkpoint (loaded with `from_single_file`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub single_file: Option<String>,
    /// For a `singleFile` model: the reference repo its module layout, scheduler and tokenizer come from.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config_repo: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<Backend>,
    pub params: String,
    pub precision: Precision,
    /// The one file in the repo that IS the model, for repos that ship a checkpoint rather than a
    /// diffusers layout; resolved to an absolute path and loaded like `singleFile`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub single_file_name: Option<String>,
    pub license: String,
    /// Approximate on-disk size, bytes (exact size is read from the HF tree).
    pub size_bytes: u64,
    /// Resident footprint on ONE card with the default quantisation, from the repo's weight files;
    /// re-measured at load — this is what the UI shows before download.
    #[serde(rename = "vramGB", serialize_with = "js::num")]
    pub vram_gb: f64,
    /// Exceeds a 24 GB card: streamed from system RAM (slower, not an out-of-memory error).
    pub streams: bool,
    /// A second 24 GB card measurably helps (sharding / MoE experts).
    pub multi_gpu: bool,
    /// Driven BY the audio (the mouth follows the words); others can never be in sync.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_driven: Option<bool>,
    /// How hard the audio drives the mouth, separate from prompt guidance.
    #[serde(skip_serializing_if = "Option::is_none", serialize_with = "js::opt")]
    pub audio_guidance: Option<f64>,
    /// Weight on the audio cross-attention; 1.0 is upstream's default.
    #[serde(skip_serializing_if = "Option::is_none", serialize_with = "js::opt")]
    pub audio_scale: Option<f64>,
    /// Other models this one cannot run without (a base model, an encoder).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub companions: Option<Vec<String>>,
    /// Absent for companions — a base or an encoder is never picked directly.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<ModelRole>,
    /// false only for models that ship trained-in content restrictions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uncensored: Option<bool>,
    /// Native pixel budget: generation is capped at this and upscaled after.
    pub max_pixels: u64,
    /// The smallest frame it still draws well: below it, rendered at this budget and downscaled.
    /// Absent: no floor.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_pixels: Option<u64>,
    /// Width/height must be a multiple of this.
    pub size_multiple: u64,
    /// Default sampler steps — tuned per model.
    pub steps: u64,
    #[serde(serialize_with = "js::num")]
    pub guidance: f64,
    /// Seconds per megapixel per sampler step on ONE 24 GB Blackwell card — an estimate;
    /// `remainingMs` switches to the measured rate within the first quarter of the steps.
    #[serde(serialize_with = "js::num")]
    pub sec_per_mp_step: f64,
    /// i2v only — native frame rate and the frame-count constraint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fps: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame_multiple: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_frames: Option<u64>,
    pub note: String,
}

/// The state a caller may read (`peer.subscribe`): live progress by `req.id`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct AiproState {
    pub broker: BrokerState,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct BrokerState {
    pub reqs: Vec<Req>,
}

// ── contract.ts ───────────────────────────────────────────────────────

/// Every task, in UI order.
pub const TASKS: &[TaskId] = TaskId::ALL;
/// Every engine capability — the older task names, still accepted.
pub const CAPS: &[Cap] = Cap::ALL;
/// Statuses of a request still in flight.
pub const LIVE: &[Status] = &[Status::Queued, Status::Active];

/// `t` names a task: a `TaskId` or a `Cap`.
pub fn is_task(t: &str) -> bool {
    TASKS.iter().any(|x| x.as_str() == t) || CAPS.iter().any(|x| x.as_str() == t)
}

/// A refusal; set `retry_after_ms` / `can_queue` with struct update syntax.
pub fn declined(kind: DeclineKind, reason: impl Into<String>) -> Declined {
    Declined { v: V1, ok: False, kind, reason: reason.into(), retry_after_ms: None, can_queue: None }
}

/// Checks a raw `need` as the caller sent it (JS truthiness); `Err` = the message to refuse with.
pub fn need_ok(v: &Value) -> Result<(), String> {
    let truthy = |x: Option<&Value>| match x {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(_) => true,
    };
    if !v.is_object() && !v.is_array() {
        return Err("need: { task?, model?, strict?, quality?, paid? }".into());
    }
    let (task, model) = (v.get("task"), v.get("model"));
    if !truthy(task) && !truthy(model) {
        return Err("need: give a task, a model, or both".into());
    }
    if truthy(task) && !task.and_then(Value::as_str).is_some_and(is_task) {
        let all: Vec<_> = TASKS.iter().map(|t| t.as_str()).collect();
        return Err(format!("need.task: one of {}", all.join(", ")));
    }
    if truthy(v.get("strict")) && !truthy(model) {
        return Err("need.strict needs need.model".into());
    }
    Ok(())
}

/// Where a model sits among the others for its role, in one word — the judgement a note's "Fastest —"
/// makes in prose, as a field a chooser can show without parsing English.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    #[serde(rename = "Best Quality")]
    BestQuality,
    Balanced,
    Fastest,
}

/// A media model's facts as listed to callers: its [`ModelSpec`] and the catalog's labels
/// (download filters and ComfyUI file maps stay aipro's).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ModelFacts {
    #[serde(flatten)]
    pub spec: ModelSpec,
    /// Why it can't run here, when the catalog knows.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unsupported: Option<String>,
    /// A checkpoint's base family.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_family: Option<CheckpointFamily>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tier: Option<Tier>,
}

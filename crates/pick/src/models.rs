//! Models — pure parsers over each runtime's API body. No I/O.

use std::sync::LazyLock;

use aipro_contract::{Cap, Mode, Quality};
use aipro_media::media_catalog::CatalogEntry;
use aipro_runners::hw::Measured;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The engine or runtime a model is served by.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(rename_all = "lowercase")]
pub enum RuntimeId {
    Ollama,
    Lmstudio,
    Llamacpp,
    Llama,
    Whisper,
    Speech,
    Music,
    Colorize,
    Forecast,
    Media,
}

impl RuntimeId {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ollama => "ollama",
            Self::Lmstudio => "lmstudio",
            Self::Llamacpp => "llamacpp",
            Self::Llama => "llama",
            Self::Whisper => "whisper",
            Self::Speech => "speech",
            Self::Music => "music",
            Self::Colorize => "colorize",
            Self::Forecast => "forecast",
            Self::Media => "media",
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Phase {
    Loading,
    Unloading,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Store {
    /// aipro's file, deletable here.
    Own,
    /// Another program's file, linked.
    Linked,
}

/// What a colorize model takes.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Colorizes {
    Image,
    Video,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Model {
    /// `<runtime>/<name>` — unique across runtimes.
    pub id: String,
    pub name: String,
    pub runtime: RuntimeId,
    pub tasks: Vec<Cap>,
    /// Weights on disk (0 = unknown).
    pub size_b: u64,
    /// GPU memory while loaded, when the engine knows better than the file size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub need_b: Option<u64>,
    pub params: String,
    pub quant: String,
    pub family: String,
    /// A paid cloud service (e.g. ollama `:cloud`), never local.
    pub paid: bool,
    /// Its runtime is up — can be served now.
    pub ready: bool,
    /// Why it cannot be, when not for the usual reason (engine down).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub not_ready: Option<String>,
    pub loaded: bool,
    /// Resident in VRAM while loaded.
    pub vram_b: u64,
    /// Loaded or loading: all on the GPUs · GPUs + RAM · RAM only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<Mode>,
    /// Its share in RAM (hybrid).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_b: Option<u64>,
    /// GPU ids it is on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpus: Option<Vec<String>>,
    /// The context in tokens: loaded, what it was started with; else what it would start with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ctx: Option<u64>,
    /// Changing now, since `since` (epoch ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<Phase>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub since: Option<u64>,
    /// Bytes to fetch before first use (absent = on disk).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub download_b: Option<u64>,
    /// Languages it speaks (speech voices); absent = any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub langs: Option<Vec<String>>,
    /// Id of the same weights served by another runtime (its twin).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub same: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store: Option<Store>,
    /// Its file, for aipro's own engines.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// Where that file really is (a link's target).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub real: Option<String>,
    /// In the catalog because this app asked for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<String>,
    /// The quality it reaches, when its engine knows (else from its size).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<Quality>,
    /// image: also changes a given image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edits: Option<bool>,
    /// video: driven by a voice track (lip-sync).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_driven: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub colorizes: Option<Colorizes>,
    /// Set when it limits use (e.g. non-commercial).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// media: the model's facts (sizes, steps, clip length…).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec: Option<CatalogEntry>,
    /// Served only when asked for by id (or pinned).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by_name: Option<bool>,
    /// The engine that runs it, when its runtime has more than one (aipro's llama: llama.cpp,
    /// Strata, Basalt, TensorFold).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    /// The weights file its engine runs, when not the listed one (Basalt runs its pack for an
    /// official GGUF).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runs: Option<String>,
}

impl Model {
    /// A model of `runtime` with only its name known.
    pub fn new(name: &str, runtime: RuntimeId, ready: bool) -> Self {
        Model {
            id: format!("{}/{name}", runtime.as_str()),
            name: name.into(),
            runtime,
            tasks: served(tasks_of(name, &[])),
            size_b: 0,
            need_b: None,
            params: String::new(),
            quant: String::new(),
            family: String::new(),
            paid: false,
            ready,
            not_ready: None,
            loaded: false,
            vram_b: 0,
            mode: None,
            ram_b: None,
            gpus: None,
            ctx: None,
            phase: None,
            since: None,
            download_b: None,
            langs: None,
            same: None,
            store: None,
            path: None,
            real: None,
            by: None,
            tier: None,
            edits: None,
            audio_driven: None,
            colorizes: None,
            license: None,
            spec: None,
            by_name: None,
            engine: None,
            runs: None,
        }
    }
}

impl Model {
    /// The engine that runs it: its own word for it, else its runtime's name.
    pub fn engine_name(&self) -> String {
        self.engine.clone().unwrap_or_else(|| {
            match self.runtime {
                RuntimeId::Ollama => "Ollama",
                RuntimeId::Lmstudio => "LM Studio",
                RuntimeId::Llamacpp | RuntimeId::Llama => "llama.cpp",
                RuntimeId::Whisper => "whisper.cpp",
                r => r.as_str(),
            }
            .to_owned()
        })
    }

    /// The weights that really run, by name: Basalt's pack for a GGUF it stands in for
    /// ("Muse-Glimmer-1.5-30B-NVFP4"), else the listed name.
    pub fn runs_name(&self) -> &str {
        self.runs.as_deref().map_or(&self.name, |r| {
            let file = r.rsplit('/').next().unwrap_or(r);
            file.rsplit_once('.').map_or(file, |x| x.0)
        })
    }

    /// What it is, as every view names it: "Muse-Glimmer-1.5-30B-NVFP4 · Basalt".
    pub fn label(&self) -> String {
        format!("{} · {}", self.runs_name(), self.engine_name())
    }
}

/// A model id (a request's, a lease's, an event's) by its [`Model::label`]; the id when unlisted.
pub fn label_of(id: &str, models: &[Model]) -> String {
    models.iter().find(|m| m.id == id).map_or_else(|| id.to_owned(), Model::label)
}

impl Measured for Model {
    fn id(&self) -> &str {
        &self.id
    }
    fn name(&self) -> &str {
        &self.name
    }
    fn runtime(&self) -> &str {
        self.runtime.as_str()
    }
    fn loaded(&self) -> bool {
        self.loaded
    }
    fn set_vram_b(&mut self, b: u64) {
        self.vram_b = b;
    }
}

const TEXT: [Cap; 3] = [Cap::Text, Cap::Translate, Cap::Classify];

/// What an OpenAI-compatible runtime can serve.
const OPENAI: [Cap; 4] = [Cap::Text, Cap::Translate, Cap::Classify, Cap::Vision];
fn served(ts: Vec<Cap>) -> Vec<Cap> {
    ts.into_iter().filter(|t| OPENAI.contains(t)).collect()
}

fn re(s: &str) -> Regex {
    Regex::new(s).expect("a valid pattern")
}

static EMBED: LazyLock<Regex> = LazyLock::new(|| re(r"embed|bge-|nomic|minilm|(?-u:\b)e5(?-u:\b)"));
static TRANSCRIBE: LazyLock<Regex> = LazyLock::new(|| re("whisper|parakeet|canary"));
static SPEECH: LazyLock<Regex> = LazyLock::new(|| re("kokoro|piper|xtts|chatterbox|mms-tts|tts"));
static AUDIO: LazyLock<Regex> = LazyLock::new(|| re("mmaudio|audioldm|stable-audio"));
static MUSIC: LazyLock<Regex> = LazyLock::new(|| re("ace-?step|musicgen"));
static VIDEO: LazyLock<Regex> = LazyLock::new(|| re("wan2|ltx|hunyuan.*video|i2v|t2v|cogvideo"));
static IMAGE: LazyLock<Regex> =
    LazyLock::new(|| re("flux|stable-diffusion|sdxl|sd3|qwen-image|hidream|z-image|chroma|kroma"));
static TRANSLATE: LazyLock<Regex> = LazyLock::new(|| re("nllb|madlad|opus-mt|m2m100"));
static VISION: LazyLock<Regex> = LazyLock::new(|| re(r"llava|-vl(?-u:\b)|vl-|vision"));

/// What a model can do, from runtime capabilities first, else its name.
/// Embedding models: nothing (no task uses them).
pub fn tasks_of(name: &str, caps: &[&str]) -> Vec<Cap> {
    let n = name.to_lowercase();
    let has = |c: &str| caps.contains(&c);
    if has("embedding") || EMBED.is_match(&n) {
        return vec![];
    }
    for (re, cap) in [
        (&TRANSCRIBE, Cap::Transcribe),
        (&SPEECH, Cap::Speech),
        (&AUDIO, Cap::Audio),
        (&MUSIC, Cap::Music),
        (&VIDEO, Cap::Video),
        (&IMAGE, Cap::Image),
        (&TRANSLATE, Cap::Translate),
    ] {
        if re.is_match(&n) {
            return vec![cap];
        }
    }
    let vision = has("vision") || VISION.is_match(&n);
    TEXT.into_iter().chain(vision.then_some(Cap::Vision)).collect()
}

/// `body[key]` when it is an array: its objects (and arrays, as JS counts them).
fn list<'a>(body: &'a Value, key: &str) -> impl Iterator<Item = &'a Value> {
    body.get(key).and_then(Value::as_array).into_iter().flatten().filter(|x| x.is_object() || x.is_array())
}
fn str_of(v: Option<&Value>) -> &str {
    v.and_then(Value::as_str).unwrap_or("")
}
/// A byte count: a finite non-negative number, whole; else 0.
fn bytes(v: Option<&Value>) -> u64 {
    v.and_then(Value::as_f64).filter(|x| x.is_finite()).map_or(0, |x| x as u64)
}
/// JS truthiness.
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(_) => true,
    }
}

static CLOUD: LazyLock<Regex> = LazyLock::new(|| re("[:-]cloud$"));

/// Ollama `/api/tags` + `/api/ps`.
pub fn parse_ollama(tags: &Value, ps: &Value) -> Vec<Model> {
    let mut running = std::collections::BTreeMap::new();
    for m in list(ps, "models") {
        running.insert(str_of(m.get("name")), bytes(m.get("size_vram")));
    }
    list(tags, "models")
        .filter(|m| !str_of(m.get("name")).is_empty())
        .map(|m| {
            let name = str_of(m.get("name"));
            let d = m.get("details");
            let detail = |k: &str| str_of(d.and_then(|d| d.get(k))).to_string();
            let caps: Vec<&str> = m
                .get("capabilities")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .map(|c| str_of(Some(c)))
                .collect();
            Model {
                tasks: served(tasks_of(name, &caps)),
                size_b: bytes(m.get("size")),
                params: detail("parameter_size"),
                quant: detail("quantization_level"),
                family: detail("family"),
                paid: CLOUD.is_match(name) || truthy(m.get("remote_host")),
                loaded: running.contains_key(name),
                vram_b: running.get(name).copied().unwrap_or(0),
                ..Model::new(name, RuntimeId::Ollama, true)
            }
        })
        .collect()
}

/// LM Studio `/api/v0/models`.
pub fn parse_lm_studio(body: &Value) -> Vec<Model> {
    list(body, "data")
        .filter(|m| !str_of(m.get("id")).is_empty())
        .map(|m| {
            let name = str_of(m.get("id"));
            let kind = str_of(m.get("type"));
            Model {
                tasks: if kind == "embeddings" {
                    vec![]
                } else {
                    served(tasks_of(name, if kind == "vlm" { &["vision"] } else { &[] }))
                },
                quant: str_of(m.get("quantization")).into(),
                family: str_of(m.get("arch")).into(),
                loaded: str_of(m.get("state")) == "loaded",
                ..Model::new(name, RuntimeId::Lmstudio, true)
            }
        })
        .collect()
}

/// Any OpenAI-compatible `/v1/models` (llama.cpp): every listed model is loaded.
pub fn parse_open_ai(body: &Value, runtime: RuntimeId) -> Vec<Model> {
    list(body, "data")
        .filter(|m| !str_of(m.get("id")).is_empty())
        .map(|m| {
            let name = str_of(m.get("id")).rsplit(['\\', '/']).next().unwrap_or("");
            Model { loaded: true, ..Model::new(name, runtime, true) }
        })
        .collect()
}

/// A shard's suffix: `x-00001-of-00003` → `00001`.
pub static SHARD: LazyLock<Regex> = LazyLock::new(|| re("-([0-9]{5})-of-([0-9]{5})$"));

/// A file and its size: a folder's files, a repo's listing.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct FileSize {
    pub path: String,
    pub size_b: u64,
}

/// `.gguf` files found on disk for a runtime that is not running. A model split in shards
/// (`x-00001-of-00003.gguf`) is one model of their total size.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Gguf {
    /// File stem, shard suffix dropped.
    pub name: String,
    /// What llama.cpp opens: the file, or its first shard.
    pub path: String,
    /// All shards.
    pub size_b: u64,
    /// Vision adapter in the same folder.
    pub mmproj: Option<String>,
    /// DFlash 2 drafter in the same folder (`dflash-<model>.gguf`, Muse Glimmer 1.5's).
    #[serde(default)]
    pub draft: Option<String>,
    pub quant: String,
    /// Reads images itself, no adapter (a Basalt pack, a FITQ pack with its vision tower).
    #[serde(default)]
    pub sees: bool,
}

static MMPROJ: LazyLock<Regex> = LazyLock::new(|| re("(?i)mmproj"));
static MTP: LazyLock<Regex> = LazyLock::new(|| re("(?i)/(?:mtp|dflash)-[^/]*$"));
static DFLASH: LazyLock<Regex> = LazyLock::new(|| re("(?i)/dflash-[^/]*$"));

/// GGUF files on disk → runnable models. Shards merge into one; vision adapters (mmproj) attach to
/// their folder's model; drafts (mtp-, dflash-) are not models: a dflash- one attaches like mmproj.
pub fn group_gguf(files: &[FileSize]) -> Vec<Gguf> {
    let ggufs: Vec<&FileSize> = files.iter().filter(|f| f.path.ends_with(".gguf")).collect();
    // JS `p.slice(p.lastIndexOf("/"))`: without a slash, the last character only.
    let adapter = |p: &str| {
        MMPROJ.is_match(match p.rfind('/') {
            Some(i) => &p[i..],
            None => last_char(p),
        })
    };
    let mut out: Vec<Gguf> = vec![];
    // each group's shards still missing (a download under way)
    let mut missing: Vec<i64> = vec![];
    for f in &ggufs {
        if adapter(&f.path) || MTP.is_match(&f.path) {
            continue;
        }
        let file = f.path.rsplit('/').next().unwrap_or("");
        let stem = file.strip_suffix(".gguf").unwrap_or(file);
        let shard = SHARD.captures(stem).map(|c| (c[1].to_string(), c[2].parse::<i64>().unwrap_or(0)));
        let name = SHARD.replace(stem, "").into_owned();
        let i = out.iter().position(|g| g.name == name).unwrap_or_else(|| {
            out.push(Gguf {
                quant: quant_of(&name),
                name,
                path: String::new(),
                size_b: 0,
                mmproj: None,
                draft: None,
                sees: false,
            });
            missing.push(shard.as_ref().map_or(0, |s| s.1));
            out.len() - 1
        });
        let g = &mut out[i];
        g.size_b += f.size_b;
        missing[i] -= i64::from(shard.is_some());
        if shard.as_ref().is_none_or(|s| s.0.parse::<u32>() == Ok(1)) {
            g.path = f.path.clone();
        }
        if g.mmproj.is_none() {
            g.mmproj =
                ggufs.iter().find(|x| adapter(&x.path) && dir_of(&x.path) == dir_of(&f.path)).map(|x| x.path.clone());
        }
        if g.draft.is_none() {
            g.draft = ggufs
                .iter()
                .find(|x| DFLASH.is_match(&x.path) && dir_of(&x.path) == dir_of(&f.path))
                .map(|x| x.path.clone());
        }
    }
    let mut missing = missing.into_iter();
    out.retain(|g| missing.next().is_some_and(|n| n <= 0) && !g.path.is_empty());
    out
}

/// A path's folder, with its slash: "a/b.gguf" → "a/"; "b.gguf" → "".
pub(crate) fn dir_of(p: &str) -> &str {
    &p[..p.rfind('/').map_or(0, |i| i + 1)]
}

fn last_char(s: &str) -> &str {
    s.char_indices().last().map_or("", |(i, _)| &s[i..])
}

static QUANT: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)(?-u:\b)(I?Q[0-9][0-9A-Za-z_]*|F16|BF16|F32)(?-u:\b)"));

/// The quantization a file name says: "x-Q4_K_M" → "Q4_K_M", else "".
pub fn quant_of(name: &str) -> String {
    QUANT.captures(name).map_or(String::new(), |c| c[1].to_uppercase())
}

/// GPU memory a model needs loaded: the engine's estimate, else the file plus ~15% for KV cache and
/// compute buffers.
pub fn vram_need(m: &Model) -> f64 {
    m.need_b.map_or(m.size_b as f64 * 1.15, |b| b as f64)
}

/// "cs-CZ" / "cs_CZ" / "CS" → "cs".
pub fn base_lang(lang: &str) -> String {
    lang.to_lowercase().split(['-', '_']).next().unwrap_or("").into()
}

/// Whether `m` can work in `lang` (no lang asked, or no limit known: yes).
pub fn speaks(m: &Model, lang: Option<&str>) -> bool {
    match (lang.filter(|l| !l.is_empty()), &m.langs) {
        (Some(l), Some(langs)) => langs.contains(&base_lang(l)),
        _ => true,
    }
}

//! Defaults aipro can download when no local model can do a task — at least one per task, small enough
//! for most machines. Data, not code. Pure.

use std::sync::LazyLock;

use aipro_contract::{Cap, Quality};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::media::MEDIA;
use crate::media_catalog::CatalogEntry;

/// The aipro engine that runs an entry.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Engine {
    Llama,
    Whisper,
    Speech,
    Media,
    Forecast,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Entry {
    /// File stem — the model's name once on disk.
    pub id: String,
    pub engine: Engine,
    pub tasks: Vec<Cap>,
    /// Hugging Face repo.
    pub repo: String,
    /// File in the repo.
    pub file: String,
    pub size_b: u64,
    pub params: String,
    pub quant: String,
    pub family: String,
    /// When not on Hugging Face as repo/file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Companion files, same folder.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub also: Option<Vec<Also>>,
    /// speech: languages it speaks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub langs: Option<Vec<String>>,
    /// Added at this app's request (not in aipro's own list).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<String>,
    /// A folder model: these repo files (complete once its marker is written).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snaps: Option<Vec<Snap>>,
    /// Other entries it cannot run without (fetched with it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub needs: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media: Option<MediaSpec>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Also {
    pub file: String,
    pub url: String,
    pub size_b: u64,
}

/// Files of a Hugging Face repo: those matching `include`, or else t2v's rules — `only` when set, else
/// everything but `deny` (prefixes), `deny_exact` and duplicate formats (unless `keep`).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct Snap {
    pub repo: String,
    /// Pinned; default main.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deny: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deny_exact: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub only: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep: Option<Vec<String>>,
}

/// How the media engine runs a model: its facts (the engine reads them), and what aipro picks it by.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct MediaSpec {
    pub spec: CatalogEntry,
    pub tier: Quality,
    /// GPU memory it holds (the engine streams what does not fit).
    pub need_b: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// image: also changes a given picture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edits: Option<bool>,
    /// video: makes its own soundtrack.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sound: Option<bool>,
    /// Only when an app names it (or the user pins it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by_name: Option<bool>,
}

const KOKORO: &str = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0";
const PIPER: &str = "https://huggingface.co/rhasspy/piper-voices/resolve/main";

/// An entry with nothing set but its engine.
fn base(engine: Engine) -> Entry {
    Entry {
        id: String::new(),
        engine,
        tasks: vec![],
        repo: String::new(),
        file: String::new(),
        size_b: 0,
        params: String::new(),
        quant: String::new(),
        family: String::new(),
        url: None,
        also: None,
        langs: None,
        by: None,
        snaps: None,
        needs: None,
        media: None,
    }
}

/// A Piper voice: the model plus its .onnx.json (every medium voice: 63.2 MB).
fn piper(path: &str, name: &str, json_b: u64) -> Entry {
    Entry {
        id: format!("piper-{name}"),
        tasks: vec![Cap::Speech],
        repo: "rhasspy/piper-voices".into(),
        file: format!("{name}.onnx"),
        url: Some(format!("{PIPER}/{path}/{name}.onnx")),
        also: Some(vec![Also {
            file: format!("{name}.onnx.json"),
            url: format!("{PIPER}/{path}/{name}.onnx.json"),
            size_b: json_b,
        }]),
        size_b: 63_201_294,
        family: "piper".into(),
        langs: Some(vec![name.chars().take(2).collect()]),
        ..base(Engine::Speech)
    }
}

/// Every entry aipro can download: its own defaults, then the media engine's.
pub static CATALOG: LazyLock<Vec<Entry>> = LazyLock::new(|| {
    let text = vec![Cap::Text, Cap::Translate, Cap::Classify];
    let mut out = vec![
        Entry {
            id: "Qwen3-4B-Instruct-2507-Q4_K_M".into(),
            tasks: text.clone(),
            repo: "unsloth/Qwen3-4B-Instruct-2507-GGUF".into(),
            file: "Qwen3-4B-Instruct-2507-Q4_K_M.gguf".into(),
            size_b: 2_497_281_120,
            params: "4B".into(),
            quant: "Q4_K_M".into(),
            family: "qwen3".into(),
            ..base(Engine::Llama)
        },
        // Strata's model: the most-used experts cached on the GPUs, the rest in RAM — ~4× llama.cpp's
        // generation rate at Q4. Four shards of one folder, complete once the marker is written.
        Entry {
            id: "Qwen3.8-Flash-Next-UD-Q4_K_XL".into(),
            tasks: text,
            repo: "unsloth/Qwen3.8-Flash-Next-GGUF".into(),
            size_b: 111_334_654_784,
            quant: "Q4_K_XL".into(),
            family: "qwen3".into(),
            snaps: Some(vec![Snap {
                repo: "unsloth/Qwen3.8-Flash-Next-GGUF".into(),
                include: Some(r"^Qwen3\.8-Flash-Next-UD-Q4_K_XL-0000[1-4]-of-00004\.gguf$".into()),
                ..Snap::default()
            }]),
            ..base(Engine::Llama)
        },
        Entry {
            id: "ggml-large-v3-turbo".into(),
            tasks: vec![Cap::Transcribe],
            repo: "ggerganov/whisper.cpp".into(),
            file: "ggml-large-v3-turbo.bin".into(),
            size_b: 1_624_555_275,
            params: "809M".into(),
            quant: "F16".into(),
            family: "whisper".into(),
            ..base(Engine::Whisper)
        },
        Entry {
            id: "ggml-base".into(),
            tasks: vec![Cap::Transcribe],
            repo: "ggerganov/whisper.cpp".into(),
            file: "ggml-base.bin".into(),
            size_b: 147_951_465,
            params: "74M".into(),
            quant: "F16".into(),
            family: "whisper".into(),
            ..base(Engine::Whisper)
        },
        Entry {
            id: "kokoro-v1.0".into(),
            tasks: vec![Cap::Speech],
            file: "kokoro-v1.0.onnx".into(),
            url: Some(format!("{KOKORO}/kokoro-v1.0.onnx")),
            also: Some(vec![Also {
                file: "voices-v1.0.bin".into(),
                url: format!("{KOKORO}/voices-v1.0.bin"),
                size_b: 28_214_398,
            }]),
            size_b: 325_532_387,
            params: "82M".into(),
            quant: "F32".into(),
            family: "kokoro".into(),
            langs: Some(["en", "es", "fr", "it", "pt", "hi", "ja", "zh"].map(String::from).to_vec()),
            ..base(Engine::Speech)
        },
        piper("cs/cs_CZ/jirka/medium", "cs_CZ-jirka-medium", 5_025),
        piper("de/de_DE/thorsten/medium", "de_DE-thorsten-medium", 4_819),
        // Amazon's zero-shot forecaster (2025): any series, no training.
        Entry {
            id: "chronos-2".into(),
            tasks: vec![Cap::Forecast],
            repo: "amazon/chronos-2".into(),
            size_b: 477_931_539,
            params: "120M".into(),
            quant: "F32".into(),
            family: "chronos".into(),
            snaps: Some(vec![Snap {
                repo: "amazon/chronos-2".into(),
                revision: Some("29ec3766d36d6f73f0696f85560a422f50e8498c".into()),
                only: Some(vec!["config.json".into(), "model.safetensors".into()]),
                ..Snap::default()
            }]),
            ..base(Engine::Forecast)
        },
    ];
    out.extend(MEDIA.iter().cloned());
    out
});

/// Bytes to download: the file and its companions.
pub fn total_b(e: &Entry) -> u64 {
    if e.snaps.is_some() { e.size_b } else { e.size_b + e.also.iter().flatten().map(|x| x.size_b).sum::<u64>() }
}

/// Where an entry's main file downloads from.
pub fn hf_url(e: &Entry) -> String {
    e.url.clone().unwrap_or_else(|| format!("https://huggingface.co/{}/resolve/main/{}", e.repo, e.file))
}

/// What a machine's GPUs run: the newest CUDA its driver supports (0 = none), and any other GPU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gpus {
    pub cuda: f64,
    pub other: bool,
}

static CUDA: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^llama-b[0-9]+-bin-ubuntu-cuda-([0-9]+\.[0-9]+)-x64\.tar\.gz$").unwrap());
static VULKAN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^llama-b[0-9]+-bin-ubuntu-vulkan-x64\.tar\.gz$").unwrap());
static CPU: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^llama-b[0-9]+-bin-ubuntu-x64\.tar\.gz$").unwrap());

/// The llama.cpp release archives for this machine, best first: CUDA on NVIDIA (the newest the driver
/// runs, + its runtime), Vulkan on other GPUs, else CPU.
pub fn llama_assets(names: &[String], gpu: Gpus) -> Vec<String> {
    let version = |n: &String| CUDA.captures(n).and_then(|c| c[1].parse::<f64>().ok());
    // the first of the newest: a stable sort's head
    let cuda = names.iter().filter_map(|n| version(n).filter(|&v| v <= gpu.cuda).map(|v| (n, v))).fold(
        None,
        |best: Option<(&String, f64)>, x| match best {
            Some(b) if b.1 >= x.1 => Some(b),
            _ => Some(x),
        },
    );
    if let Some((n, _)) = cuda {
        let rt = format!("cudart-{n}");
        return std::iter::once(n.clone()).chain(names.iter().find(|x| **x == rt).cloned()).collect();
    }
    let re = if gpu.other || (gpu.cuda != 0.0 && !gpu.cuda.is_nan()) { &VULKAN } else { &CPU };
    names.iter().find(|n| re.is_match(n)).cloned().into_iter().collect()
}

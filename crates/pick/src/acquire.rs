//! Any model an app names → a catalog entry aipro can download and run, or the reason it can't.
//! Pure: listing a repo's files is the caller's I/O.
//!
//! ```text
//! hf:owner/repo            the repo's Q4_K_M GGUF (the usual size/quality balance),
//!                          or the whole repo when it is a diffusers pipeline
//! hf:owner/repo:Q8_0       that quant
//! hf:owner/repo/path/file  that file
//! https://huggingface.co/owner/repo/resolve/main/path/file
//! ```

use std::sync::LazyLock;

use aipro_contract::{Cap, ModelKind, ModelRole, ModelSpec, Precision, Quality};
use aipro_media::catalog::{Also, Engine, Entry, MediaSpec, Snap};
use aipro_media::media_catalog::CatalogEntry;
use aipro_runners::hw::GB;
use regex::Regex;

use crate::gb;
use crate::models::{FileSize, SHARD, dir_of, quant_of, tasks_of};
use crate::pick::billions;

/// A file of a Hugging Face repo, as its listing says.
pub type HfFile = FileSize;

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Spec {
    pub repo: String,
    pub file: Option<String>,
    pub quant: Option<String>,
}

fn re(s: &str) -> Regex {
    Regex::new(s).expect("a valid pattern")
}

/// JS `.`: anything but a line terminator.
const ANY: &str = r"[^\n\r\x{2028}\x{2029}]";

static URL: LazyLock<Regex> = LazyLock::new(|| {
    re(&format!(
        r"^https?://(?:huggingface\.co|hf\.co)/([0-9A-Za-z_.-]+/[0-9A-Za-z_.-]+)/(?:resolve|blob)/[^/]+/({ANY}+)$"
    ))
});
static HF: LazyLock<Regex> =
    LazyLock::new(|| re(&format!(r"^hf:([0-9A-Za-z_.-]+/[0-9A-Za-z_.-]+)(?:/({ANY}+)|:([0-9A-Za-z_.-]+))?$")));

/// `hf:owner/repo[:QUANT][/file]` or a Hugging Face file URL; None: neither.
pub fn parse_spec(s: &str) -> Option<Spec> {
    if let Some(c) = URL.captures(s) {
        return Some(Spec { repo: c[1].into(), file: Some(c[2].into()), quant: None });
    }
    let c = HF.captures(s)?;
    Some(Spec {
        repo: c[1].into(),
        file: c.get(2).map(|m| m.as_str().into()),
        quant: c.get(3).map(|m| m.as_str().to_uppercase()),
    })
}

fn base(p: &str) -> &str {
    p.rsplit('/').next().unwrap_or(p)
}
fn stem_of(p: &str) -> &str {
    let b = base(p);
    b.strip_suffix(".gguf").unwrap_or(b)
}
static MMPROJ: LazyLock<Regex> = LazyLock::new(|| re("(?i)mmproj"));
fn adapter(p: &str) -> bool {
    MMPROJ.is_match(base(p))
}
/// The model a GGUF file is part of: its stem without the shard suffix.
fn unsharded(p: &str) -> String {
    SHARD.replace(stem_of(p), "").into_owned()
}

const DIFFUSERS: &str = "model_index.json";

/// The file the spec means: the named one, else the GGUF in its quant — or a diffusers pipeline's
/// model_index.json.
pub fn choose_file<'a>(sp: &Spec, files: &'a [HfFile]) -> Result<&'a HfFile, String> {
    if let Some(file) = &sp.file {
        return files.iter().find(|f| f.path == *file).ok_or_else(|| format!("{} has no file {file}", sp.repo));
    }
    let weights: Vec<&HfFile> = files
        .iter()
        .filter(|f| {
            let shard = SHARD.captures(stem_of(&f.path)).map_or(1.0, |c| c[1].parse().unwrap_or(f64::NAN));
            f.path.ends_with(".gguf") && !adapter(&f.path) && shard == 1.0
        })
        .collect();
    if weights.is_empty() {
        return files
            .iter()
            .find(|f| f.path == DIFFUSERS)
            .ok_or_else(|| format!("{} has no GGUF — name the file: hf:{}/<file>", sp.repo, sp.repo));
    }
    let q = sp.quant.as_deref().unwrap_or("Q4_K_M");
    if let Some(f) = weights.iter().find(|f| quant_of(&unsharded(&f.path)) == q) {
        return Ok(f);
    }
    let mut has: Vec<String> = vec![];
    for f in &weights {
        let q = quant_of(&unsharded(&f.path));
        if !q.is_empty() && !has.contains(&q) {
            has.push(q);
        }
    }
    Err(format!("{} has no {q} GGUF (has: {})", sp.repo, has.join(", ")))
}

fn url(repo: &str, path: &str) -> String {
    format!("https://huggingface.co/{repo}/resolve/main/{path}")
}
fn companion(repo: &str, f: &HfFile) -> Also {
    Also { file: base(&f.path).into(), url: url(repo, &f.path), size_b: f.size_b }
}
/// `8B`, or "" when the name says no size. JS number text: 8 → "8", 0.5 → "0.5".
fn params_of(id: &str) -> String {
    let b = billions(id);
    if b != 0.0 { format!("{b}B") } else { String::new() }
}

static F16: LazyLock<Regex> = LazyLock::new(|| re("(?i)f16"));
static WHISPER: LazyLock<Regex> = LazyLock::new(|| re(&format!(r"^ggml-{ANY}*\.bin$")));
static VAD: LazyLock<Regex> = LazyLock::new(|| re("(?i)silero|vad"));

/// The entry for `f` of `repo`: its engine from the file, its shards and vision adapter (GGUF) or
/// voice config (Piper) as companions.
pub fn entry_of(repo: &str, f: &HfFile, files: &[HfFile]) -> Result<Entry, String> {
    let e = engine_entry(repo, f, files)?;
    // the id names a folder that a cancelled download deletes: never one above or at the store
    if e.id.is_empty() || e.id.starts_with('.') || e.id.contains('/') {
        return Err(format!("{}: not a usable model name", f.path));
    }
    Ok(e)
}

fn engine_entry(repo: &str, f: &HfFile, files: &[HfFile]) -> Result<Entry, String> {
    let name = base(&f.path);
    if f.path == DIFFUSERS {
        return pipeline_of(repo, files);
    }
    let common = Entry {
        id: String::new(),
        engine: Engine::Llama,
        tasks: vec![],
        repo: repo.into(),
        file: name.into(),
        size_b: f.size_b,
        params: String::new(),
        quant: String::new(),
        family: String::new(),
        url: Some(url(repo, &f.path)),
        also: None,
        langs: None,
        by: None,
        snaps: None,
        needs: None,
        media: None,
    };
    if name.ends_with(".gguf") {
        if adapter(name) {
            return Err(format!("{name} is a vision adapter, not a model"));
        }
        let id = unsharded(name);
        let shards = files.iter().filter(|x| {
            x.path != f.path
                && dir_of(&x.path) == dir_of(&f.path)
                && unsharded(&x.path) == id
                && SHARD.is_match(stem_of(&x.path))
        });
        // the adapter in the same folder; f16 if there are several
        let mut mms: Vec<&HfFile> =
            files.iter().filter(|x| adapter(&x.path) && dir_of(&x.path) == dir_of(&f.path)).collect();
        mms.sort_by_key(|x| !F16.is_match(&x.path));
        let mm = mms.first().copied();
        let caps: &[&str] = if mm.is_some() { &["vision"] } else { &[] };
        let tasks = tasks_of(&id, caps).into_iter().filter(|&t| t != Cap::Vision || mm.is_some()).collect();
        let also = shards.chain(mm).map(|x| companion(repo, x)).collect();
        return Ok(Entry { params: params_of(&id), quant: quant_of(&id), id, tasks, also: Some(also), ..common });
    }
    if WHISPER.is_match(name) && !VAD.is_match(name) {
        return Ok(Entry {
            id: name.strip_suffix(".bin").unwrap_or(name).into(),
            engine: Engine::Whisper,
            tasks: vec![Cap::Transcribe],
            quant: quant_of(name),
            family: "whisper".into(),
            ..common
        });
    }
    let cfg = files.iter().find(|x| x.path == format!("{}.json", f.path));
    if let (Some(stem), Some(cfg)) = (name.strip_suffix(".onnx"), cfg) {
        return Ok(Entry {
            id: format!("piper-{stem}"),
            engine: Engine::Speech,
            tasks: vec![Cap::Speech],
            also: Some(vec![companion(repo, cfg)]),
            family: "piper".into(),
            langs: Some(vec![stem.chars().take(2).collect::<String>().to_lowercase()]),
            ..common
        });
    }
    Err(format!(
        "aipro has no engine for {name} yet (it runs GGUF, whisper ggml-*.bin, Piper .onnx voices and diffusers pipelines)"
    ))
}

const WEIGHT: &str = r"\.(safetensors|bin|pt|pth|ckpt|onnx|gguf|msgpack|h5)$";
static WEIGHT_RE: LazyLock<Regex> = LazyLock::new(|| re(WEIGHT));
static VARIANT: LazyLock<Regex> = LazyLock::new(|| re(r"\.(fp16|fp32|bf16)\.(safetensors|bin)$"));

/// JS's `s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")`.
fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if ".*+?^${}()|[]\\".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// A diffusers pipeline (images or video): the media engine runs it, its components taking turns on
/// one GPU — so it needs its largest component (loaded in bf16, ≤ its size on disk) plus room to work.
/// Each component's plain weights are fetched (.safetensors, else .bin — never the fp16/bf16
/// duplicates), with every config and tokenizer file.
///
/// `snaps[0].include` is a JS pattern with a lookahead, as the TS wrote it (the `regex` crate cannot
/// compile it).
fn pipeline_of(repo: &str, files: &[HfFile]) -> Result<Entry, String> {
    let id = repo.split('/').nth(1).unwrap_or("").to_lowercase();
    let kind = tasks_of(&id, &[]);
    if kind.iter().any(|t| matches!(t, Cap::Audio | Cap::Music | Cap::Speech | Cap::Transcribe)) {
        return Err(format!(
            "{repo} is a {} pipeline — aipro runs diffusers pipelines for images and video",
            kind[0].as_str()
        ));
    }
    let mut parts: Vec<(&str, Vec<&HfFile>)> = vec![];
    for f in files {
        if !f.path.contains('/') || !WEIGHT_RE.is_match(&f.path) || VARIANT.is_match(&f.path) {
            continue;
        }
        let top = &f.path[..f.path.find('/').unwrap_or(0)];
        match parts.iter_mut().find(|p| p.0 == top) {
            Some(p) => p.1.push(f),
            None => parts.push((top, vec![f])),
        }
    }
    let weights: Vec<Vec<&HfFile>> = parts
        .into_iter()
        .map(|(_, fs)| {
            let safe = |f: &&HfFile| f.path.ends_with(".safetensors");
            if fs.iter().any(safe) { fs.into_iter().filter(safe).collect() } else { fs }
        })
        .collect();
    if weights.is_empty() {
        return Err(format!("{repo} has no diffusers weights"));
    }
    let size = |fs: &Vec<&HfFile>| fs.iter().map(|f| f.size_b).sum::<u64>();
    let video = kind.contains(&Cap::Video);
    let params = params_of(&id);
    let size_b: u64 = weights.iter().map(size).sum();
    let need_b = weights.iter().map(size).max().unwrap_or(0) + 4 * GB;
    let include = format!(
        "^({}|[^/]+/(?!.*{WEIGHT}).+|{})$",
        escape(DIFFUSERS),
        weights.iter().flatten().map(|f| escape(&f.path)).collect::<Vec<_>>().join("|")
    );
    // what the engine reads; the class comes from model_index.json at run
    let spec = ModelSpec {
        id: id.clone(),
        kind: if video { ModelKind::I2v } else { ModelKind::T2i },
        name: repo.into(),
        repo: repo.into(),
        revision: "main".into(),
        pipeline: String::new(),
        single_file: None,
        config_repo: None,
        backend: None,
        params: params.clone(),
        precision: Precision::Bf16,
        single_file_name: None,
        license: String::new(),
        size_bytes: size_b,
        vram_gb: (need_b as f64 / 1e9).ceil(),
        streams: false,
        multi_gpu: false,
        audio_driven: None,
        audio_guidance: None,
        audio_scale: None,
        companions: None,
        role: Some(if video { ModelRole::Video } else { ModelRole::Image }),
        uncensored: None,
        max_pixels: if video { 832 * 480 } else { 1024 * 1024 },
        min_pixels: None,
        size_multiple: 16,
        steps: if video { 40 } else { 30 },
        guidance: 5.0,
        sec_per_mp_step: 0.0,
        fps: video.then_some(16),
        frame_multiple: video.then_some(4),
        max_frames: video.then_some(81),
        note: format!("{repo}, added at an app's request"),
    };
    Ok(Entry {
        id,
        engine: Engine::Media,
        tasks: vec![if video { Cap::Video } else { Cap::Image }],
        repo: repo.into(),
        file: String::new(),
        size_b,
        params,
        quant: "BF16".into(),
        family: String::new(),
        url: None,
        also: None,
        langs: None,
        by: None,
        snaps: Some(vec![Snap { repo: repo.into(), include: Some(include), ..Snap::default() }]),
        needs: None,
        media: Some(MediaSpec {
            spec: CatalogEntry {
                spec,
                deny: vec![],
                deny_exact: None,
                only: None,
                unsupported: None,
                keep: None,
                base_family: None,
                tier: None,
                comfy_files: None,
            },
            tier: Quality::Normal,
            need_b,
            license: None,
            edits: None,
            sound: None,
            by_name: None,
        }),
    })
}

/// Why this machine can't hold the model loaded, or None. Speech and forecasts run on the CPU.
/// `fit_b`: usable GPU memory plus free RAM.
pub fn cant_run(e: &Entry, total_b: u64, fit_b: u64) -> Option<String> {
    if matches!(e.engine, Engine::Speech | Engine::Forecast) {
        return None;
    }
    let need = e.media.as_ref().map_or(total_b as f64 * 1.15, |m| m.need_b as f64);
    (need > fit_b as f64)
        .then(|| format!("{} needs ~{} of GPU memory + RAM; this machine has {}", e.id, gb(need), gb(fit_b as f64)))
}

/// Why the download must not start, or None. It keeps max(10 GB, 5%) of the disk free — a full disk
/// breaks every program on it, not only aipro.
pub fn cant_store(need_b: u64, free_b: u64, disk_b: u64) -> Option<String> {
    let keep = (10 * GB) as f64;
    let keep = keep.max(disk_b as f64 * 0.05);
    (free_b as f64 - (need_b as f64) < keep).then(|| {
        format!(
            "not enough disk: needs {}, {} free and aipro keeps {} free",
            gb(need_b as f64),
            gb(free_b as f64),
            gb(keep)
        )
    })
}

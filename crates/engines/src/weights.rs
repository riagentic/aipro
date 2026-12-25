//! The user's own weights: LoRAs (`<models>/loras`) and single-file checkpoints
//! (`<models>/checkpoints`). Each is identified from its own safetensors header — read once per
//! file version, never the weights. A file appearing in the folder IS the install.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::SystemTime;

use aipro_contract::CheckpointFamily;
use aipro_contract::{Cap, LoraFile, LoraRole, ModelKind, Quality};
use aipro_io::paths::{self, store_changed};
use aipro_media::catalog::{Engine, Entry, MediaSpec};
use aipro_media::checkpoint::{checkpoint_id, checkpoint_spec, fingerprint_checkpoint};
use aipro_media::lora::{BUILTIN_LORAS, LoraInfo, fingerprint, parse_lora_source};
use aipro_pick::acquire::cant_store;
use regex::Regex;
use serde_json::Value;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

use crate::flight::{Flights, Say};
use crate::{NET, lock};

pub fn loras_dir() -> PathBuf {
    paths::models().join("loras")
}
pub fn checkpoints_dir() -> PathBuf {
    paths::models().join("checkpoints")
}

/// A bare file name inside one of the folders — never a path (a name can come from a pasted URL,
/// percent-decoded).
pub fn is_plain_name(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(['\\', '/', '\0'])
}

fn within(dir: &Path, name: &str) -> Result<PathBuf, String> {
    if !is_plain_name(name) {
        return Err(format!("not a plain file name: {}", Value::from(name)));
    }
    Ok(dir.join(name))
}

/// Enough for any real header; the largest seen is ~250 KB.
const HEADER_PROBE: usize = 4 * 1024 * 1024;
/// An adapter, not a checkpoint: anything larger is a mistake.
const MAX_LORA_BYTES: u64 = 4 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq)]
pub struct Header {
    pub keys: Vec<String>,
    pub metadata: BTreeMap<String, String>,
}

/// A safetensors header: an 8-byte little-endian length, then that many bytes of JSON keyed by
/// tensor name, the trainer's notes under `__metadata__`. Pure.
pub fn parse_header(bytes: &[u8]) -> Result<Header, String> {
    let len = bytes.get(..8).ok_or("not a safetensors file")?;
    let n = u64::from_le_bytes(len.try_into().unwrap_or_default());
    if n == 0 || n > (bytes.len() - 8) as u64 {
        return Err("safetensors header is truncated or invalid".into());
    }
    let h: serde_json::Map<String, Value> =
        serde_json::from_slice(&bytes[8..8 + n as usize]).map_err(|e| e.to_string())?;
    let metadata = h
        .get("__metadata__")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string())))
        .collect();
    Ok(Header { keys: h.keys().filter(|k| *k != "__metadata__").cloned().collect(), metadata })
}

type Cached = (u64, Option<SystemTime>, Header);
static HEADERS: LazyLock<Mutex<HashMap<PathBuf, Cached>>> = LazyLock::new(Mutex::default);

/// A file's header, cached by its size and time.
async fn header_of(path: &Path) -> Result<Header, String> {
    let e = |e: std::io::Error| format!("{}: {e}", path.display());
    let st = tokio::fs::metadata(path).await.map_err(e)?;
    let at = (st.len(), st.modified().ok());
    if let Some(h) = lock(&HEADERS).get(path).filter(|c| (c.0, c.1) == at) {
        return Ok(h.2.clone());
    }
    let mut buf = Vec::with_capacity(HEADER_PROBE);
    tokio::fs::File::open(path).await.map_err(e)?.take(HEADER_PROBE as u64).read_to_end(&mut buf).await.map_err(e)?;
    let h = parse_header(&buf)?;
    lock(&HEADERS).insert(path.into(), (at.0, at.1, h.clone()));
    Ok(h)
}

async fn safetensors(dir: &Path) -> Vec<String> {
    let mut out = vec![];
    if let Ok(mut rd) = tokio::fs::read_dir(dir).await {
        while let Ok(Some(e)) = rd.next_entry().await {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.ends_with(".safetensors") && !e.file_type().await.is_ok_and(|t| t.is_dir()) {
                out.push(name);
            }
        }
    }
    out.sort();
    out
}

// ── checkpoints ───────────────────────────────────────────────────────

/// Every checkpoint as a media entry (the engine loads it from its file). One that cannot be read
/// as safetensors is skipped: the folder is the user's, a stray file is not aipro's error.
pub async fn checkpoint_entries() -> Vec<Entry> {
    let dir = checkpoints_dir();
    let mut out = vec![];
    for name in safetensors(&dir).await {
        let path = dir.join(&name);
        let Ok(h) = header_of(&path).await else { continue };
        let info = fingerprint_checkpoint(&h.keys);
        let Ok(st) = tokio::fs::metadata(&path).await else { continue };
        if info.family == CheckpointFamily::Unknown {
            continue;
        }
        let spec = checkpoint_spec(&name, &path.to_string_lossy(), st.len(), &info);
        out.push(Entry {
            id: checkpoint_id(&name),
            engine: Engine::Media,
            tasks: vec![if info.kind == ModelKind::T2i { Cap::Image } else { Cap::Video }],
            repo: String::new(),
            file: name,
            size_b: st.len(),
            params: info.label.into(),
            quant: spec.spec.precision.as_str().to_uppercase(),
            family: info.family.as_str().into(),
            url: None,
            also: None,
            langs: None,
            by: None,
            snaps: None,
            needs: spec.spec.companions.clone(),
            media: Some(MediaSpec {
                need_b: (spec.spec.vram_gb * 1e9) as u64,
                spec,
                tier: Quality::Normal,
                license: Some("as supplied".into()),
                edits: None,
                sound: None,
                by_name: Some(true), // the user's own: never another app's default
            }),
        });
    }
    out
}

// ── LoRAs ─────────────────────────────────────────────────────────────

/// A distillation adapter's step count, by its file name.
fn builtin_steps(name: &str) -> u64 {
    BUILTIN_LORAS.iter().find(|b| b.urls.iter().any(|u| u.ends_with(&format!("/{name}")))).map_or(0, |b| b.steps)
}

/// What a LoRA file is, as an app sees it: the models it attaches to are the catalog's of its
/// architecture and every checkpoint of a matching one.
fn file_of(name: &str, size_b: u64, info: &LoraInfo, checkpoints: &[Entry]) -> LoraFile {
    let f = info.family;
    let steps = builtin_steps(name);
    let models = f.map_or(vec![], |f| {
        let own = checkpoints
            .iter()
            .filter(|c| c.media.as_ref().and_then(|m| m.spec.base_family).is_some_and(|b| f.bases().contains(&b)));
        f.models()
            .iter()
            .map(|id| id.to_string())
            .chain(own.map(|c| c.id.clone()))
            .map(|id| format!("media/{id}"))
            .collect()
    });
    LoraFile {
        name: name.into(),
        size_b,
        family: f.map(|f| f.as_str().into()),
        label: f.map_or("unrecognised", |f| f.label()).into(),
        title: info.title.clone(),
        role: f.map_or(LoraRole::Image, |f| f.role()),
        models,
        steps: (steps > 0).then_some(steps),
    }
}

pub async fn loras() -> Vec<LoraFile> {
    let ckpts = checkpoint_entries().await;
    let dir = loras_dir();
    let mut out = vec![];
    for name in safetensors(&dir).await {
        let path = dir.join(&name);
        // not safetensors, or truncated: skipped
        let (Ok(h), Ok(st)) = (header_of(&path).await, tokio::fs::metadata(&path).await) else { continue };
        out.push(file_of(&name, st.len(), &fingerprint(&h.keys, &h.metadata), &ckpts));
    }
    out
}

/// Steps a request's LoRAs set (a distillation adapter's), or 0.
pub fn loras_steps(names: &[String]) -> u64 {
    names.iter().map(|n| builtin_steps(n)).find(|&n| n > 0).unwrap_or(0)
}

/// The Hub token goes to the Hub only — never to a pasted third-party link.
fn get(url: &str) -> reqwest::RequestBuilder {
    let req = NET.get(url);
    let hub = reqwest::Url::parse(url).is_ok_and(|u| u.host_str() == Some("huggingface.co"));
    match std::env::var("HF_TOKEN") {
        Ok(token) if hub && !token.is_empty() => req.bearer_auth(token),
        _ => req,
    }
}

/// At most HEADER_PROBE bytes of a response, then hang up (a server that ignores Range sends the
/// whole file).
async fn prefix(mut res: reqwest::Response) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(HEADER_PROBE);
    while out.len() < HEADER_PROBE {
        let Some(c) = res.chunk().await.map_err(|e| e.to_string())? else { break };
        out.extend_from_slice(&c[..c.len().min(HEADER_PROBE - out.len())]);
    }
    Ok(out)
}

/// Fetch a LoRA by URL or `owner/repo:file.safetensors`: its header first (what it fits, before a
/// gigabyte comes down), then the file, renamed into place when whole. Already there: that file.
pub async fn add_lora(source: &str, got: &(dyn Fn(u64, u64) + Send + Sync)) -> Result<LoraFile, String> {
    let src = parse_lora_source(source)
        .ok_or("a LoRA is a .safetensors URL, or owner/repo:file.safetensors on Hugging Face")?;
    let dir = loras_dir();
    let dest = within(&dir, &src.name)?;
    if !tokio::fs::metadata(&dest).await.is_ok_and(|m| m.is_file()) {
        // one download per file: a second caller joins the first
        let (key, url, to) = (dest.to_string_lossy().into_owned(), src.url.clone(), dest.clone());
        LORAS.join(&key, move |say| fetch_lora(url, dir, to, say), |(n, total)| got(n, total)).await?;
    }
    let h = header_of(&dest).await?;
    let size = tokio::fs::metadata(&dest).await.map_err(|e| format!("{}: {e}", dest.display()))?.len();
    Ok(file_of(&src.name, size, &fingerprint(&h.keys, &h.metadata), &checkpoint_entries().await))
}

static LORAS: Flights<(), (u64, u64)> = Flights::new();

async fn fetch_lora(url: String, dir: PathBuf, dest: PathBuf, got: Say<(u64, u64)>) -> Result<(), String> {
    let probe = get(&url).header("range", format!("bytes=0-{HEADER_PROBE}")).send().await;
    let probe = probe.map_err(|e| e.to_string())?;
    if !probe.status().is_success() {
        return Err(format!("cannot read {} (HTTP {})", url, probe.status().as_u16()));
    }
    parse_header(&prefix(probe).await?)?; // a safetensors file, or refuse
    tokio::fs::create_dir_all(&dir).await.map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut res = get(&url).send().await.map_err(|e| e.to_string())?;
    if !res.status().is_success() {
        return Err(format!("download failed (HTTP {})", res.status().as_u16()));
    }
    let total = res.content_length().unwrap_or(0);
    if total > MAX_LORA_BYTES {
        return Err(format!("{:.1} GB is too large for a LoRA — that looks like a checkpoint", total as f64 / 1e9));
    }
    let (free, size) = crate::acquire::disk().await?;
    // an unsaid length may be as large as a LoRA gets
    if let Some(no) = cant_store(if total > 0 { total } else { MAX_LORA_BYTES }, free, size) {
        return Err(no);
    }
    let part = PathBuf::from(format!("{}.part", dest.display()));
    let body = async {
        let e = |e: std::io::Error| format!("{}: {e}", part.display());
        let mut sink = tokio::fs::File::create(&part).await.map_err(e)?;
        let mut n = 0;
        while let Some(c) = res.chunk().await.map_err(|e| e.to_string())? {
            n += c.len() as u64;
            if n > MAX_LORA_BYTES {
                return Err("larger than 4 GB — not a LoRA".to_string());
            }
            sink.write_all(&c).await.map_err(e)?;
            got((n, total));
        }
        sink.flush().await.map_err(e)?;
        if total > 0 && n != total {
            return Err(format!("download incomplete: {n} of {total} bytes"));
        }
        Ok(())
    };
    // a failed or cancelled LoRA leaves no part behind (it never resumes)
    let left = Part(&part);
    body.await?;
    std::mem::forget(left);
    tokio::fs::rename(&part, &dest).await.map_err(|e| format!("{}: {e}", dest.display()))?;
    store_changed();
    Ok(())
}

/// Removes a partial file when dropped.
struct Part<'a>(&'a Path);
impl Drop for Part<'_> {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(self.0);
    }
}

/// Delete a LoRA aipro holds (a link goes, never what it points at).
pub async fn remove_lora(name: &str) -> Result<bool, String> {
    let gone = tokio::fs::remove_file(within(&loras_dir(), name)?).await.is_ok();
    if gone {
        store_changed();
    }
    Ok(gone)
}

static GEMMA: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)gemma-3-12b.*\.gguf$").unwrap());
static MMPROJ: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)mmproj").unwrap());

/// A Gemma 3 12B GGUF among aipro's models (LTX-2 reads its prompt with it), or "".
pub async fn gemma_gguf() -> String {
    fn walk(dir: &Path, depth: u32) -> Option<PathBuf> {
        for e in std::fs::read_dir(dir).ok()?.flatten() {
            let (p, name) = (e.path(), e.file_name().to_string_lossy().into_owned());
            if GEMMA.is_match(&name) && !MMPROJ.is_match(&name) {
                return Some(p);
            }
            if depth > 0
                && std::fs::metadata(&p).is_ok_and(|m| m.is_dir())
                && let Some(hit) = walk(&p, depth - 1)
            {
                return Some(hit);
            }
        }
        None
    }
    let found = tokio::task::spawn_blocking(|| walk(&paths::models(), 3)).await.ok().flatten();
    found.map(|p| p.to_string_lossy().into_owned()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st(json: &str) -> Vec<u8> {
        let mut b = (json.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(json.as_bytes());
        b
    }

    #[test]
    fn header_keys_and_notes() {
        let h = parse_header(&st(r#"{"__metadata__":{"ss_output_name":"x","n":1},"a.weight":{},"b":{}}"#)).unwrap();
        assert_eq!(h.keys, ["a.weight", "b"]);
        assert_eq!(h.metadata, BTreeMap::from([("ss_output_name".into(), "x".into())]));
        assert_eq!(parse_header(b"1234").unwrap_err(), "not a safetensors file");
        assert_eq!(parse_header(&st("{}")[..9]).unwrap_err(), "safetensors header is truncated or invalid");
        assert_eq!(parse_header(&0u64.to_le_bytes()).unwrap_err(), "safetensors header is truncated or invalid");
    }

    #[test]
    fn plain_names_only() {
        for n in ["a.safetensors", "a b", "…"] {
            assert!(is_plain_name(n), "{n}");
        }
        for n in ["", ".", "..", "a/b", "a\\b", "a\0"] {
            assert!(!is_plain_name(n), "{n:?}");
        }
        assert_eq!(within(Path::new("/l"), "../x").unwrap_err(), "not a plain file name: \"../x\"");
    }

    #[test]
    fn distillation_steps_by_file_name() {
        let wan = "wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors";
        assert_eq!(builtin_steps(wan), 4);
        assert_eq!(loras_steps(&["mine.safetensors".into(), wan.into()]), 4);
        assert_eq!(loras_steps(&[]), 0);
    }
}

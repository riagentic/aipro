//! Resumable downloads with progress, size check and atomic rename. A dropped download keeps its
//! `.part` (the next one resumes it); [`drop_entry`] removes a cancelled model's files.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use aipro_io::paths::{self, store_changed};
use aipro_media::catalog::{Engine, Entry, hf_url};
use aipro_media::media_catalog::wants_file;
use aipro_pick::acquire::cant_store;
use regex::Regex;
use tokio::io::{AsyncSeekExt as _, AsyncWriteExt as _};

use crate::acquire::{disk, list_repo};
use crate::flight::{Flights, Say};
use crate::run::{Progress, Say as SayProgress};
use crate::{NET, exists, tool};

/// Bytes so far of the total (0: unknown).
pub type Got<'a> = &'a (dyn Fn(u64, u64) + Send + Sync);

/// `url` into `dest`: resumed from `dest.part` when the server takes a range, retried with a
/// backoff after a network drop, renamed into place only when whole.
pub async fn download(url: &str, dest: &Path, got: Got<'_>) -> Result<(), String> {
    let part = PathBuf::from(format!("{}.part", dest.display()));
    for attempt in 0.. {
        match fetch(url, dest, &part, got).await {
            Ok(()) => return Ok(()),
            Err(e) if attempt >= 3 => return Err(e),
            Err(_) => tokio::time::sleep(Duration::from_secs(1 << attempt)).await,
        }
    }
    unreachable!()
}

/// The version marker a download's server gave for the bytes in `part` (the `…​.part.etag` beside
/// it): a resume is only the same file when the server still answers for that version.
fn tag_of(part: &Path) -> PathBuf {
    PathBuf::from(format!("{}.etag", part.display()))
}

async fn tag(part: &Path) -> Option<String> {
    let t = tokio::fs::read_to_string(tag_of(part)).await.ok()?;
    let t = t.trim().to_string();
    (!t.is_empty()).then_some(t)
}

/// Forget a part and the version it held.
async fn drop_part(part: &Path) {
    let _ = tokio::fs::remove_file(part).await;
    let _ = tokio::fs::remove_file(tag_of(part)).await;
}

async fn fetch(url: &str, dest: &Path, part: &Path, got: Got<'_>) -> Result<(), String> {
    let e = |e: std::io::Error| format!("{}: {e}", part.display());
    // each attempt: the folder may have gone meanwhile
    tokio::fs::create_dir_all(dest.parent().unwrap_or(Path::new("/"))).await.map_err(e)?;
    let have = tokio::fs::metadata(part).await.map_or(0, |m| m.len());
    let held = tag(part).await;
    let mut req = NET.get(url);
    if have > 0 {
        req = req.header("range", format!("bytes={have}-"));
        // A file re-uploaded under the same name must not be spliced onto the old half: a server
        // holding another version answers the whole of it instead.
        if let Some(t) = &held {
            req = req.header("if-range", t);
        }
    }
    let mut res = req.send().await.map_err(|e| e.to_string())?;
    let served = res.headers().get("etag").and_then(|v| v.to_str().ok()).map(String::from);
    let status = res.status().as_u16();
    // past the end (a whole file never renamed, a changed one): the next try starts over
    if status == 416 {
        drop_part(part).await;
    }
    if !res.status().is_success() {
        return Err(format!("HTTP {status} for {url}"));
    }
    let resumed = status == 206;
    if resumed && held.is_some() && served.as_ref() != held.as_ref() {
        // a server that takes a range whatever the tag it was asked for: the halves are of two
        // versions, so neither is the file
        drop_part(part).await;
        return Err(format!("{url}: the file changed on the server; starting over"));
    }
    if let Some(t) = served.as_ref().filter(|_| held.is_none() || !resumed) {
        tokio::fs::write(tag_of(part), t).await.map_err(e)?;
    }
    let start = if resumed { have } else { 0 };
    let total = res.content_length().map_or(0, |n| start + n);
    // At `start`, not appended: a write a cancelled try left in flight lands at its own offset
    // (the same bytes), never shifts this one's.
    let mut f = tokio::fs::OpenOptions::new().write(true).create(true).truncate(false).open(part).await.map_err(e)?;
    f.set_len(start).await.map_err(e)?;
    f.seek(std::io::SeekFrom::Start(start)).await.map_err(e)?;
    let mut n = start;
    let mut shown: Option<Instant> = None;
    while let Some(chunk) = res.chunk().await.map_err(|e| e.to_string())? {
        f.write_all(&chunk).await.map_err(e)?;
        n += chunk.len() as u64;
        if shown.is_none_or(|s| s.elapsed() > Duration::from_millis(250)) {
            shown = Some(Instant::now());
            got(n, total);
        }
    }
    f.flush().await.map_err(e)?;
    drop(f);
    if total > 0 && n != total {
        return Err(format!("short download: {n} of {total} bytes"));
    }
    got(n, total);
    tokio::fs::rename(part, dest).await.map_err(e)?;
    let _ = tokio::fs::remove_file(tag_of(part)).await;
    Ok(())
}

/// A file's SHA-256, lowercase hex. Blocking: call from `spawn_blocking`.
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    std::io::copy(&mut std::fs::File::open(path)?, &mut h)?;
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Unpack a .tar.gz into `dir` (system tar).
pub async fn untar(archive: &Path, dir: &Path) -> Result<(), String> {
    tokio::fs::create_dir_all(dir).await.map_err(|e| format!("{}: {e}", dir.display()))?;
    let (a, d) = (archive.to_string_lossy(), dir.to_string_lossy());
    let out = tool("tar", &["-xzf", &a, "-C", &d], Duration::from_secs(600)).await.ok_or("tar: did not run")?;
    if !out.status.success() {
        return Err(format!("tar: {}", String::from_utf8_lossy(&out.stderr).chars().take(300).collect::<String>()));
    }
    Ok(())
}

pub(crate) fn engine_name(e: Engine) -> String {
    serde_json::to_value(e).ok().and_then(|v| v.as_str().map(String::from)).unwrap_or_default()
}

/// Where a catalog model lives once downloaded.
pub fn entry_dir(e: &Entry) -> PathBuf {
    paths::models().join(engine_name(e.engine)).join(&e.id)
}

/// Remove what a cancelled download of `e` left: the parts of it and its companions, never a model
/// that is whole, nor one another caller still fetches.
pub async fn drop_partial(e: &Entry, all: &[Entry]) {
    for x in with_needs(e, all) {
        let dir = entry_dir(&x);
        if !is_complete(&x).await && !FETCHES.live(&dir.to_string_lossy()) {
            let _ = tokio::fs::remove_dir_all(dir).await;
        }
    }
}

/// Written last into a folder model: every file arrived.
pub const COMPLETE: &str = ".aipro-complete";
/// t2v's mark on a folder it finished (its copies are linked in).
pub const T2V_COMPLETE: &str = ".t2v-complete";

/// Every file of a catalog model is on disk: its own, and the companions and shards beside it
/// (a 70B in two parts, a projector) — one missing is a model that cannot load.
async fn all_there(dir: &Path, e: &Entry) -> bool {
    let own = std::iter::once(e.file.as_str());
    let also = e.also.iter().flatten().map(|a| a.file.as_str());
    for file in own.chain(also) {
        if !exists(dir.join(file)).await {
            return false;
        }
    }
    true
}

/// Every file of a catalog model is on disk.
pub async fn is_complete(e: &Entry) -> bool {
    let dir = entry_dir(e);
    if e.snaps.is_none() {
        return all_there(&dir, e).await;
    }
    exists(dir.join(COMPLETE)).await || exists(dir.join(T2V_COMPLETE)).await
}

/// A model and the entries it needs (each once), as entries.
pub fn with_needs(e: &Entry, all: &[Entry]) -> Vec<Entry> {
    let needs = e.needs.iter().flatten().flat_map(|id| all.iter().filter(move |x| x.engine == e.engine && &x.id == id));
    std::iter::once(e).chain(needs).cloned().collect()
}

/// Fetch what is missing of a model and what it needs; `got` reports the bytes of all of it
/// together.
pub async fn fetch_model(e: &Entry, all: &[Entry], got: Got<'_>) -> Result<(), String> {
    let mut missing = vec![];
    for x in with_needs(e, all) {
        if !is_complete(&x).await {
            missing.push(x);
        }
    }
    let total: u64 = missing.iter().map(|x| x.size_b).sum();
    let mut done = 0;
    for x in &missing {
        fetch_entry(x, &|n, _| got(done + n, total)).await?;
        done += x.size_b;
    }
    Ok(())
}

/// A file of a model: where it goes, where it comes from, its size.
struct RepoFile {
    file: String,
    url: String,
    size_b: u64,
}

/// The files a catalog model is made of: its file and companions, or every matching file of its
/// repos (a folder model).
async fn files_of(e: &Entry) -> Result<Vec<RepoFile>, String> {
    let Some(snaps) = &e.snaps else {
        let main = RepoFile { file: e.file.clone(), url: hf_url(e), size_b: e.size_b };
        let also =
            e.also.iter().flatten().map(|a| RepoFile { file: a.file.clone(), url: a.url.clone(), size_b: a.size_b });
        return Ok(std::iter::once(main).chain(also).collect());
    };
    let mut out = vec![];
    for s in snaps {
        let rev = s.revision.as_deref().unwrap_or("main");
        let include = s.include.as_deref().map(Include::new).transpose()?;
        let or_none = |x: &Option<Vec<String>>| x.clone().unwrap_or_default();
        let (deny, keep, deny_exact, only) =
            (or_none(&s.deny), or_none(&s.keep), or_none(&s.deny_exact), or_none(&s.only));
        let wanted = |p: &str| match &include {
            Some(i) => i.is_match(p),
            None => wants_file(p, &deny, &keep, &deny_exact, &only),
        };
        for f in list_repo(&s.repo, rev).await? {
            if wanted(&f.path) {
                let url = format!("https://huggingface.co/{}/resolve/{rev}/{}", s.repo, f.path);
                out.push(RepoFile { file: f.path, url, size_b: f.size_b });
            }
        }
    }
    Ok(out)
}

/// A snap's `include`: a JavaScript pattern. The one form the `regex` crate cannot take — a
/// diffusers pipeline's "any file in a folder but weights", `[^/]+/(?!.*W).+` — is matched by hand,
/// the rest of the pattern as written.
struct Include {
    rest: Regex,
    /// W of the lookahead alternative.
    not: Option<Regex>,
}

const LOOKAHEAD: &str = "[^/]+/(?!.*";

/// Groups open at the end of a pattern piece (escapes and `[…]` classes skipped).
fn depth(s: &str) -> i32 {
    let (mut d, mut esc, mut class) = (0, false, false);
    for c in s.chars() {
        match c {
            _ if esc => esc = false,
            '\\' => esc = true,
            ']' if class => class = false,
            _ if class => {}
            '[' => class = true,
            '(' => d += 1,
            ')' => d -= 1,
            _ => {}
        }
    }
    d
}

impl Include {
    fn new(src: &str) -> Result<Include, String> {
        let bad = |e: &str| format!("a download pattern aipro cannot read ({e}): {src}");
        let Some(at) = src.find(LOOKAHEAD) else {
            return Ok(Include { rest: Regex::new(src).map_err(|e| bad(&e.to_string()))?, not: None });
        };
        // the lookahead's own closing parenthesis, then `.+` ends the alternative
        let body = at + LOOKAHEAD.len();
        let close = (body..src.len()).find(|&i| src.as_bytes()[i] == b')' && depth(&src[body..i]) == 0);
        let end = close.filter(|&e| src[e + 1..].starts_with(".+")).ok_or_else(|| bad("unclosed lookahead"))?;
        let not = Regex::new(&src[body..end]).map_err(|e| bad(&e.to_string()))?;
        // one alternative of the pattern's `^(…)$`: drop it with one `|` beside it
        let (mut from, mut to) = (at, end + 3);
        let top = src.starts_with("^(") && src.ends_with(")$") && depth(&src[..at]) == 1;
        let alone = (src[..from].ends_with('|') || from == 2) && (src[to..].starts_with('|') || to == src.len() - 2);
        if src[..from].ends_with('|') {
            from -= 1;
        } else if src[to..].starts_with('|') {
            to += 1;
        }
        let rest = format!("{}{}", &src[..from], &src[to..]);
        if !top || !alone || rest.contains("(?") {
            return Err(bad("a lookahead aipro does not know"));
        }
        Ok(Include { rest: Regex::new(&rest).map_err(|e| bad(&e.to_string()))?, not: Some(not) })
    }

    fn is_match(&self, p: &str) -> bool {
        // JS `.` stops at a line terminator
        let line = |s: &str| !s.is_empty() && !s.contains(['\n', '\r', '\u{2028}', '\u{2029}']);
        self.rest.is_match(p)
            || self.not.as_ref().is_some_and(|w| {
                p.split_once('/').is_some_and(|(dir, tail)| !dir.is_empty() && line(tail) && !w.is_match(tail))
            })
    }
}

static FETCHES: Flights<String, (u64, u64)> = Flights::new();

/// Download a catalog model (its file and companions) into aipro's store; `got(bytes, total)`
/// reports all files together. One download per model: a second caller joins the first.
pub async fn fetch_entry(e: &Entry, got: Got<'_>) -> Result<String, String> {
    let dir = entry_dir(e);
    let key = dir.to_string_lossy().into_owned();
    let e = e.clone();
    FETCHES.join(&key, move |say| fetch_files(e, dir, say), |(n, t)| got(n, t)).await
}

async fn fetch_files(e: Entry, dir: PathBuf, got: Say<(u64, u64)>) -> Result<String, String> {
    // Never through a link: a model folder that points at another program's store is that
    // program's, and aipro does not write into it.
    let models = paths::models();
    let store = tokio::fs::canonicalize(&models).await.unwrap_or(models);
    if let Ok(real) = tokio::fs::canonicalize(&dir).await
        && !real.starts_with(&store)
    {
        return Err(format!(
            "{}: its folder links to {} — another program's copy; aipro will not write there",
            e.id,
            real.display()
        ));
    }
    let files = files_of(&e).await?;
    let total: u64 = files.iter().map(|f| f.size_b).sum();
    let size = async |p: PathBuf| tokio::fs::metadata(p).await.map_or(0, |m| m.len());
    // what is already here (whole files, partial .part files) needs no room
    let mut have = 0;
    for f in &files {
        let dest = dir.join(&f.file);
        have += size(dest.clone()).await.max(size(PathBuf::from(format!("{}.part", dest.display()))).await);
    }
    let d = disk().await?;
    if let Some(no) = cant_store(total.saturating_sub(have), d.0, d.1) {
        return Err(no);
    }
    let mut done = 0;
    for f in &files {
        let dest = dir.join(&f.file);
        if tokio::fs::metadata(&dest).await.ok().map(|m| m.len()) != Some(f.size_b) {
            download(&f.url, &dest, &|n, _| got((done + n, total))).await?;
            // Bytes that all arrived are not the file the catalog lists: a copy re-uploaded, a
            // proxy's page. Kept, it would count as here and fail to load every time.
            let len = tokio::fs::metadata(&dest).await.map_or(0, |m| m.len());
            if len != f.size_b {
                let _ = tokio::fs::remove_file(&dest).await;
                return Err(format!("{}: {len} bytes, not the {} the catalog lists", f.file, f.size_b));
            }
        }
        done += f.size_b;
    }
    if e.snaps.is_some() {
        tokio::fs::write(dir.join(COMPLETE), "").await.map_err(|err| format!("{}: {err}", dir.display()))?;
    }
    store_changed();
    Ok(dir.join(&e.file).to_string_lossy().into_owned())
}

/// A `got` that reports download progress the way requests show it.
pub fn downloading(progress: SayProgress, what: String) -> impl Fn(u64, u64) + Send + Sync {
    move |n, total| {
        let g = |b: u64| b as f64 / (1u64 << 30) as f64;
        let pct = if total > 0 { n as f64 / total as f64 } else { -1.0 };
        let note = format!("{what} · {:.2} of {:.2} GB", g(n), g(total));
        progress(Progress::new("download", Some(pct), Some(note)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aipro_media::catalog::Also;

    const DIFFUSERS: &str = r"^(model_index\.json|[^/]+/(?!.*\.(safetensors|bin|pt|pth|ckpt|onnx|gguf|msgpack|h5)$).+|transformer/d-00001-of-00002\.safetensors|transformer/d-00002-of-00002\.safetensors|text_encoder/model\.safetensors|vae/diffusion_pytorch_model\.safetensors)$";
    const FLASH_NEXT: &str = r"^Qwen3\.8-Flash-Next-UD-Q4_K_XL-0000[1-4]-of-00004\.gguf$";
    const PATHS: &[&str] = &[
        "model_index.json",
        "README.md",
        "transformer/config.json",
        "transformer/d-00001-of-00002.safetensors",
        "transformer/d-00003-of-00002.safetensors",
        "transformer/other.safetensors",
        "text_encoder/model.safetensors",
        "text_encoder/model.fp16.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.bin",
        "tokenizer/vocab.json",
        "tokenizer/merges.txt",
        "scheduler/scheduler_config.json",
        "/x.json",
        "a/",
        "a/b/c.json",
        "a/b/c.gguf",
        "a/b.gguf/c.txt",
        "a./gguf",
        "x.safetensors",
        "model_index.jsonx",
        "a/.gguf",
        "a/x.GGUF",
        "a/x.h5",
        "a/x.h5.txt",
        "a/b\nc.json",
        "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
        "Qwen3.8-Flash-Next-UD-Q4_K_XL-00005-of-00004.gguf",
        "sub/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf",
    ];

    fn matched(src: &str) -> Vec<&'static str> {
        let i = Include::new(src).unwrap();
        PATHS.iter().copied().filter(|p| i.is_match(p)).collect()
    }

    /// A model in two parts with a projector, as the catalog lists one: the pieces beside its file.
    fn split_entry() -> Entry {
        Entry {
            id: "big-70b".into(),
            engine: Engine::Llama,
            tasks: vec![],
            repo: "org/big".into(),
            file: "big-00001-of-00002.gguf".into(),
            size_b: 10,
            params: String::new(),
            quant: String::new(),
            family: String::new(),
            url: None,
            also: Some(vec![
                Also { file: "big-00002-of-00002.gguf".into(), url: String::new(), size_b: 10 },
                Also { file: "mmproj.gguf".into(), url: String::new(), size_b: 1 },
            ]),
            langs: None,
            by: None,
            snaps: None,
            needs: None,
            media: None,
        }
    }

    #[tokio::test]
    async fn a_model_is_complete_only_with_the_files_beside_it() {
        let dir = std::env::temp_dir().join(format!("aipro-download-files-{}", std::process::id()));
        struct Gone(PathBuf);
        impl Drop for Gone {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _gone = Gone(dir.clone());
        std::fs::create_dir_all(&dir).unwrap();
        let e = split_entry();
        let touch = |f: &str| std::fs::write(dir.join(f), b"x").unwrap();
        // the first shard alone: a model that cannot load, not a model aipro has
        touch(&e.file);
        assert!(!all_there(&dir, &e).await);
        touch("big-00002-of-00002.gguf");
        assert!(!all_there(&dir, &e).await, "a projector is a file of it too");
        touch("mmproj.gguf");
        assert!(all_there(&dir, &e).await);
        // a partial download is not the file
        std::fs::rename(dir.join("mmproj.gguf"), dir.join("mmproj.gguf.part")).unwrap();
        assert!(!all_there(&dir, &e).await);
    }

    // Expected: `new RegExp(src).test(p)` under Node 24 on the same paths.
    #[test]
    fn include_matches_as_javascript_does() {
        assert_eq!(
            matched(DIFFUSERS),
            [
                "model_index.json",
                "transformer/config.json",
                "transformer/d-00001-of-00002.safetensors",
                "text_encoder/model.safetensors",
                "vae/diffusion_pytorch_model.safetensors",
                "tokenizer/vocab.json",
                "tokenizer/merges.txt",
                "scheduler/scheduler_config.json",
                "a/b/c.json",
                "a/b.gguf/c.txt",
                "a./gguf",
                "a/x.GGUF",
                "a/x.h5.txt",
            ]
        );
        assert_eq!(matched(FLASH_NEXT), ["Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"]);
        // the alternative first, or last
        let all_but_bin: Vec<&str> = PATHS
            .iter()
            .copied()
            .filter(|p| {
                !p.ends_with(".bin")
                    && !p.contains('\n')
                    && p.split_once('/').is_some_and(|(d, t)| !d.is_empty() && !t.is_empty())
            })
            .collect();
        let first = matched(r"^([^/]+/(?!.*\.(bin)$).+|model_index\.json)$");
        assert_eq!(first[0], "model_index.json");
        assert_eq!(first[1..], all_but_bin);
        let last = matched(r"^(x|[^/]+/(?!.*\.(bin|h5)$).+)$");
        assert_eq!(last, all_but_bin.iter().copied().filter(|p| !p.ends_with(".h5")).collect::<Vec<_>>());
        for unknown in [r"^(a(?!b))$", r"^(a|([^/]+/(?!.*\.bin$).+))$", r"^(a|[^/]+/(?!.*\.bin$).+b)$", r"^(?!x)y$"] {
            assert!(Include::new(unknown).is_err(), "{unknown}: refused, never mismatched");
        }
    }

    #[test]
    fn needs_once_and_dirs() {
        let base = |id: &str, needs: Option<Vec<String>>| Entry {
            id: id.into(),
            engine: Engine::Media,
            tasks: vec![],
            repo: String::new(),
            file: String::new(),
            size_b: 1,
            params: String::new(),
            quant: String::new(),
            family: String::new(),
            url: None,
            also: None,
            langs: None,
            by: None,
            snaps: None,
            needs,
            media: None,
        };
        let all =
            [base("a", Some(vec!["s".into()])), base("s", None), Entry { engine: Engine::Llama, ..base("s", None) }];
        let parts: Vec<String> = with_needs(&all[0], &all).into_iter().map(|e| e.id).collect();
        assert_eq!(parts, ["a", "s"]);
        assert!(entry_dir(&all[2]).ends_with("models/llama/s"));
    }
}

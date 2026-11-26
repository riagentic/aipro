//! Where aipro keeps things. `AIPRO_HOME` moves all of it.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;

static HOME: LazyLock<PathBuf> = LazyLock::new(|| match std::env::var_os("AIPRO_HOME") {
    Some(h) => h.into(),
    None => PathBuf::from(std::env::var_os("HOME").unwrap_or_else(|| ".".into())).join(".aipro"),
});

/// `$AIPRO_HOME`, else `~/.aipro`.
pub fn home() -> &'static Path {
    &HOME
}
pub fn outputs() -> PathBuf {
    home().join("outputs")
}
pub fn models() -> PathBuf {
    home().join("models")
}
/// Pid files (`<name>.pid`) and aipro's own bookkeeping.
pub fn run() -> PathBuf {
    home().join("run")
}
/// Remote apps' keys — hashes only, owner-only (the door reads it).
pub fn remote_keys() -> PathBuf {
    home().join("remote-keys.json")
}

/// A fresh output path: `~/.aipro/outputs/<engine>-<time>-<rand>-<suffix>`.
pub async fn out_file(engine: &str, suffix: &str) -> std::io::Result<PathBuf> {
    let dir = outputs();
    tokio::fs::create_dir_all(&dir).await?;
    let ms = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64;
    let mut r = [0u8; 3];
    // SAFETY: writes at most `r.len()` bytes into `r`.
    unsafe { libc::getrandom(r.as_mut_ptr().cast(), r.len(), 0) };
    Ok(dir.join(format!("{engine}-{}-{:02x}{:02x}{:02x}-{suffix}", base36(ms), r[0], r[1], r[2])))
}

/// JavaScript's `n.toString(36)`.
fn base36(mut n: u64) -> String {
    let mut s = Vec::new();
    loop {
        s.push(b"0123456789abcdefghijklmnopqrstuvwxyz"[(n % 36) as usize]);
        n /= 36;
        if n == 0 {
            break;
        }
    }
    s.reverse();
    String::from_utf8(s).unwrap_or_default()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found {
    pub path: PathBuf,
    pub size_b: u64,
}

/// Files under `dir` (to `depth` levels) whose name matches — symlinks
/// followed, so a model linked into aipro's store counts like a real file.
pub async fn files_in(dir: PathBuf, depth: u32, matches: impl Fn(&str) -> bool + Send + 'static) -> Vec<Found> {
    tokio::task::spawn_blocking(move || {
        let mut out = Vec::new();
        walk(&dir, depth, &matches, &mut out);
        out
    })
    .await
    .unwrap_or_default()
}

fn walk(dir: &Path, depth: u32, matches: &dyn Fn(&str) -> bool, out: &mut Vec<Found>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let path = e.path();
        let Ok(st) = std::fs::metadata(&path) else { continue }; // follows links; Err = broken link
        if st.is_dir() && depth > 0 {
            walk(&path, depth - 1, matches, out);
        } else if st.is_file() && matches(&e.file_name().to_string_lossy()) {
            out.push(Found { path, size_b: st.len() });
        }
    }
}

static GEN: AtomicU64 = AtomicU64::new(0);

/// Bumped when aipro adds or removes a model: engines rescan at once.
pub fn store_changed() {
    GEN.fetch_add(1, Ordering::Relaxed);
}

/// A scan of the store, cached until aipro adds or removes a model (or 30 s
/// pass: another program may have). Callers during a scan wait for it and
/// share it — none gets the list from before a download that just finished.
pub struct StoreScan<T, F> {
    scan: F,
    last: tokio::sync::Mutex<Option<(Instant, u64, T)>>,
}

impl<T: Clone, E, F: Fn() -> Fut, Fut: Future<Output = Result<T, E>>> StoreScan<T, F> {
    pub fn new(scan: F) -> Self {
        StoreScan { scan, last: tokio::sync::Mutex::new(None) }
    }

    pub async fn get(&self) -> Result<T, E> {
        let mut last = self.last.lock().await;
        let gen_now = GEN.load(Ordering::Relaxed);
        if let Some((at, seen, v)) = &*last
            && at.elapsed() < Duration::from_secs(30)
            && *seen == gen_now
        {
            return Ok(v.clone());
        }
        let at = Instant::now();
        *last = None; // failed: the next caller scans again
        let v = (self.scan)().await?;
        *last = Some((at, gen_now, v.clone()));
        Ok(v)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Store {
    Own,
    Linked,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Place {
    pub store: Store,
    pub real: PathBuf,
}

/// The store's real path, cached once it resolves (before the store exists,
/// the literal path, uncached).
fn real_store() -> PathBuf {
    static REAL: OnceLock<PathBuf> = OnceLock::new();
    if let Some(p) = REAL.get() {
        return p.clone();
    }
    match std::fs::canonicalize(models()) {
        Ok(p) => REAL.get_or_init(|| p).clone(),
        Err(_) => models(),
    }
}

/// Where a model file really is, and whose: `Own` — in aipro's store
/// (aipro downloaded it, aipro may delete it) · `Linked` — another
/// program's file, linked in (never deleted here).
pub async fn place(path: &Path) -> Place {
    let store = real_store();
    let real = tokio::fs::canonicalize(path).await.unwrap_or_else(|_| path.to_path_buf());
    Place { store: if real != store && real.starts_with(&store) { Store::Own } else { Store::Linked }, real }
}

const TOP: [&str; 7] = ["llama", "whisper", "speech", "music", "media", "lmstudio", "ollama"];

/// What deleting a model removes: its own folder in the store (with its
/// shards and companions), or the bare file. None: not in the store. Pure.
pub fn deletion_target(real: &Path, store: &Path) -> Option<PathBuf> {
    let rel: Vec<_> = real.strip_prefix(store).ok()?.components().collect();
    let first = rel.first()?.as_os_str().to_str().unwrap_or("");
    let keep = if TOP.contains(&first) { 2 } else { 1 }; // engine folder, then the model's
    Some(if rel.len() > keep { store.join(rel[..keep].iter().collect::<PathBuf>()) } else { real.to_path_buf() })
}

/// Delete a model aipro downloaded. Linked models are other programs'
/// files: refused. Links inside the folder go, never what they point at.
pub async fn remove_own(path: &Path) -> Result<PathBuf, String> {
    let real = tokio::fs::canonicalize(path).await.map_err(|e| format!("{}: {e}", path.display()))?;
    let target =
        deletion_target(&real, &real_store()).ok_or_else(|| format!("{} is not aipro's own file", path.display()))?;
    let dir = tokio::fs::symlink_metadata(&target).await.is_ok_and(|m| m.is_dir());
    if dir { tokio::fs::remove_dir_all(&target).await } else { tokio::fs::remove_file(&target).await }
        .map_err(|e| format!("{}: {e}", target.display()))?;
    store_changed();
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TempDir;
    use std::sync::Arc;
    use std::sync::atomic::AtomicU32;

    #[test]
    fn base36_matches_js() {
        assert_eq!(base36(0), "0");
        assert_eq!(base36(35), "z");
        assert_eq!(base36(1_764_000_000_000), "midc1z40");
    }

    #[test]
    fn deletion_targets() {
        let s = Path::new("/h/models");
        let t = |p: &str| deletion_target(Path::new(p), s).map(|p| p.to_string_lossy().into_owned());
        assert_eq!(t("/h/models/llama/qwen/a-00001-of-00002.gguf").as_deref(), Some("/h/models/llama/qwen"));
        assert_eq!(t("/h/models/llama/bare.gguf").as_deref(), Some("/h/models/llama/bare.gguf"));
        assert_eq!(t("/h/models/other/x/y.bin").as_deref(), Some("/h/models/other"));
        assert_eq!(t("/h/models/file.bin").as_deref(), Some("/h/models/file.bin"));
        assert_eq!(t("/h/models"), None);
        assert_eq!(t("/h/models2/x"), None);
        assert_eq!(t("/elsewhere/x"), None);
    }

    #[tokio::test]
    async fn files_in_follows_links() {
        let d = TempDir::new();
        let p = d.path();
        std::fs::create_dir_all(p.join("a/b")).unwrap();
        std::fs::write(p.join("a/one.gguf"), b"12").unwrap();
        std::fs::write(p.join("a/b/deep.gguf"), b"1").unwrap();
        std::fs::write(p.join("skip.txt"), b"1").unwrap();
        std::os::unix::fs::symlink(p.join("a/one.gguf"), p.join("link.gguf")).unwrap();
        std::os::unix::fs::symlink(p.join("gone"), p.join("broken.gguf")).unwrap();
        let mut f = files_in(p.to_path_buf(), 1, |n| n.ends_with(".gguf")).await;
        f.sort_by(|a, b| a.path.cmp(&b.path));
        let names: Vec<_> = f.iter().map(|x| (x.path.strip_prefix(p).unwrap().to_owned(), x.size_b)).collect();
        assert_eq!(names, [(PathBuf::from("a/one.gguf"), 2), (PathBuf::from("link.gguf"), 2)]);
        assert!(files_in(p.join("missing"), 3, |_| true).await.is_empty());
    }

    #[tokio::test]
    async fn store_scan_caches_until_changed() {
        let n = Arc::new(AtomicU32::new(0));
        let c = n.clone();
        let s = StoreScan::new(move || {
            let c = c.clone();
            async move { Ok::<_, ()>(c.fetch_add(1, Ordering::Relaxed)) }
        });
        assert_eq!(s.get().await, Ok(0));
        assert_eq!(s.get().await, Ok(0));
        store_changed();
        assert_eq!(s.get().await, Ok(1));
        let failing = StoreScan::new(|| async { Err::<u32, _>("down") });
        assert_eq!(failing.get().await, Err("down"));
    }
}

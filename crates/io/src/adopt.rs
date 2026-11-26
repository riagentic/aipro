//! Models other runtimes already keep on this machine, LINKED into aipro's store — never copied:
//! LM Studio's folder, each local Ollama model (its weights and vision adapter), and t2v's media
//! models aipro knows. aipro's engines then serve them with or without those runtimes running;
//! `<models>` lists every model there is. Links aipro made are kept true: one whose target is gone
//! is removed. Never removes a real file or anything a link points at. Blocking I/O: call from
//! `spawn_blocking`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use aipro_media::media::MEDIA;
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OllamaModel {
    /// "qwen3:1.7b", "ns/name:tag".
    pub name: String,
    pub weights: PathBuf,
    pub projector: Option<PathBuf>,
    /// The weights' SHA-256 (hex).
    pub sha: String,
}

/// Where Ollama keeps models: its service's folder, then the user's.
pub fn ollama_roots(home: &Path) -> Vec<PathBuf> {
    vec!["/usr/share/ollama/.ollama/models".into(), home.join(".ollama/models")]
}

/// Entries of `dir`; none when it cannot be read.
fn entries(dir: &Path) -> Vec<fs::DirEntry> {
    fs::read_dir(dir).map(|rd| rd.flatten().collect()).unwrap_or_default()
}

/// Ollama's local models from its manifests (cloud models have no weights).
pub fn ollama_models(roots: &[PathBuf]) -> Vec<OllamaModel> {
    fn walk(root: &Path, dir: &Path, parts: &mut Vec<String>, out: &mut Vec<OllamaModel>) {
        for e in entries(dir) {
            let (Ok(t), name) = (e.file_type(), e.file_name().to_string_lossy().into_owned()) else { continue };
            if t.is_dir() {
                parts.push(name);
                walk(root, &e.path(), parts, out);
                parts.pop();
                continue;
            }
            if !t.is_file() || parts.len() < 2 {
                continue;
            }
            let m: Value = fs::read(e.path()).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
            let layer = |kind: &str| {
                m.get("layers")?.as_array()?.iter().find_map(|l| {
                    l.get("mediaType")?.as_str()?.ends_with(&format!(".{kind}")).then_some(l.get("digest")?.as_str()?)
                })
            };
            let Some(w) = layer("model") else { continue };
            // registry/namespace/name/tag; the default library drops its prefix
            let (last, ns) = parts.split_last().expect("two parts or more");
            let ns = ns.iter().filter(|x| *x != "registry.ollama.ai" && *x != "library");
            let full: Vec<&str> = ns.chain([last]).map(String::as_str).collect();
            let blob = |d: &str| root.join("blobs").join(d.replacen(':', "-", 1));
            out.push(OllamaModel {
                name: format!("{}:{name}", full.join("/")),
                weights: blob(w),
                projector: layer("projector").map(blob),
                sha: w.replacen("sha256:", "", 1),
            });
        }
    }
    let mut out = Vec::new();
    for root in roots {
        walk(root, &root.join("manifests"), &mut Vec::new(), &mut out);
    }
    out
}

fn ioe(p: &Path) -> impl Fn(io::Error) -> String + '_ {
    move |e| format!("{}: {e}", p.display())
}

/// Follows links: false for a broken one.
fn exists(p: &Path) -> bool {
    fs::metadata(p).is_ok()
}

fn is_link(p: &Path) -> bool {
    fs::symlink_metadata(p).is_ok_and(|m| m.is_symlink())
}

/// A link at `at` to `target` (replacing a link elsewhere; a real file there is an error).
fn link(target: &Path, at: &Path) -> Result<(), String> {
    let now = fs::read_link(at).ok();
    if now.as_deref() == Some(target) {
        return Ok(());
    }
    if now.is_some() {
        fs::remove_file(at).map_err(ioe(at))?;
    }
    if let Some(dir) = at.parent() {
        fs::create_dir_all(dir).map_err(ioe(dir))?;
    }
    symlink(target, at).map_err(ioe(at))
}

/// Drop links (and emptied folders) under `dir` that are not in `keep` or whose target is gone.
fn prune(dir: &Path, keep: &HashSet<PathBuf>) -> Result<(), String> {
    for e in entries(dir) {
        let (path, Ok(t)) = (e.path(), e.file_type()) else { continue };
        if t.is_dir() {
            prune(&path, keep)?;
            if fs::read_dir(&path).map_err(ioe(&path))?.next().is_none() {
                fs::remove_dir(&path).map_err(ioe(&path))?;
            }
        } else if t.is_symlink() && (!keep.contains(&path) || !exists(&path)) {
            fs::remove_file(&path).map_err(ioe(&path))?;
        }
    }
    Ok(())
}

/// aipro's own copy: a real folder (not a link) holding anything but links.
fn own_copy(dir: &Path) -> Result<bool, String> {
    if !fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
        return Ok(false);
    }
    for e in fs::read_dir(dir).map_err(ioe(dir))? {
        if !e.and_then(|e| e.file_type()).map_err(ioe(dir))?.is_symlink() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A link aipro made into `dir` (one pointing elsewhere is the user's).
fn links_into(p: &Path, dir: &Path) -> bool {
    fs::read_link(p).is_ok_and(|t| t.starts_with(dir) && t != dir)
}

/// A folder aipro made of links only: its links go, then it (never what they point at).
fn drop_links(at: &Path) -> Result<(), String> {
    for e in entries(at) {
        if e.file_type().is_ok_and(|t| t.is_symlink()) {
            fs::remove_file(e.path()).map_err(ioe(&e.path()))?;
        }
    }
    let _ = fs::remove_dir(at); // only an emptied folder goes
    Ok(())
}

/// Adopting's places and memory: one per aipro (the caller keeps it; `&self`, so it may be shared).
pub struct Adopt {
    /// The user's home: `.lmstudio`, `.t2v`.
    home: PathBuf,
    /// aipro's model store (`paths::models()`).
    models: PathBuf,
    ollama: Vec<PathBuf>,
    last: AtomicU64,
    /// Ollama model → its weights file, as of the last adopt.
    seen: Mutex<Arc<HashMap<String, String>>>,
}

impl Adopt {
    pub fn new(home: PathBuf, models: PathBuf) -> Self {
        let ollama = ollama_roots(&home);
        Adopt { home, models, ollama, last: AtomicU64::new(0), seen: Mutex::default() }
    }

    /// Where Ollama keeps each model's weights (as of the last adopt).
    pub fn ollama_files(&self) -> Arc<HashMap<String, String>> {
        self.seen.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Where LM Studio keeps models (its own setting, else its default).
    fn lm_studio_dir(&self) -> PathBuf {
        let s: Option<Value> =
            fs::read(self.home.join(".lmstudio/settings.json")).ok().and_then(|b| serde_json::from_slice(&b).ok());
        match s.as_ref().and_then(|s| s.get("downloadsFolder")?.as_str()) {
            Some(d) => d.into(),
            None => self.home.join(".lmstudio/models"),
        }
    }

    /// Keeps the links in step with LM Studio, Ollama and t2v — at most once a minute (`now_ms`:
    /// Unix ms; sooner: no work). `Ok`: what could not be linked, each with its cause (the rest
    /// was). `Err`: the cause that stopped it.
    pub fn adopt(&self, now_ms: u64) -> Result<Vec<String>, String> {
        let due = |last: u64| (now_ms.saturating_sub(last) >= 60_000).then_some(now_ms);
        if self.last.try_update(Ordering::Relaxed, Ordering::Relaxed, due).is_err() {
            return Ok(Vec::new());
        }
        fs::create_dir_all(&self.models).map_err(ioe(&self.models))?;
        let lms = self.lm_studio_dir();
        let lms_at = self.models.join("lmstudio");
        if exists(&lms) {
            link(&lms, &lms_at)?;
        } else if is_link(&lms_at) {
            let _ = fs::remove_file(&lms_at);
        }
        let ollama = self.models.join("ollama");
        let mut keep = HashSet::new();
        let models = ollama_models(&self.ollama);
        let seen = models.iter().map(|m| (m.name.clone(), m.weights.to_string_lossy().into_owned())).collect();
        *self.seen.lock().unwrap_or_else(|p| p.into_inner()) = Arc::new(seen);
        for m in &models {
            // the file is named as Ollama names the model: llama serves it as llama/<name:tag>, the
            // twin of ollama/<name:tag>
            let flat = m.name.replace('/', "_");
            let dir = ollama.join(&flat);
            let weights = dir.join(format!("{flat}.gguf"));
            link(&m.weights, &weights)?;
            keep.insert(weights);
            if let Some(p) = &m.projector {
                let mm = dir.join(format!("mmproj-{flat}.gguf"));
                link(p, &mm)?;
                keep.insert(mm);
            }
        }
        prune(&ollama, &keep)?;
        let mut warnings = self.adopt_media()?;
        for kind in ["loras", "checkpoints"] {
            warnings.extend(self.adopt_weights(kind));
        }
        Ok(warnings)
    }

    /// t2v's LoRAs and checkpoints, each file linked into aipro's folder of the same name — unless
    /// aipro holds a real file by that name. A link whose file is gone goes.
    fn adopt_weights(&self, kind: &str) -> Vec<String> {
        let from = self.home.join(".t2v/models").join(kind);
        let to = self.models.join(kind);
        let mut names = HashSet::new();
        let mut warnings = Vec::new();
        for f in entries(&from) {
            let name = f.file_name().to_string_lossy().into_owned();
            if !f.file_type().is_ok_and(|t| t.is_file()) || !name.ends_with(".safetensors") {
                continue;
            }
            let at = to.join(&name);
            if !fs::symlink_metadata(&at).is_ok_and(|m| m.is_file())
                && let Err(e) = link(&f.path(), &at)
            {
                warnings.push(format!("adopt {kind}/{name}: {e}"));
            }
            names.insert(name);
        }
        for f in entries(&to) {
            let at = f.path();
            let gone = !names.contains(&*f.file_name().to_string_lossy());
            if gone
                && f.file_type().is_ok_and(|t| t.is_symlink())
                && links_into(&at, &from)
                && let Err(e) = fs::remove_file(&at)
            {
                warnings.push(format!("adopt {kind}: {}: {e}", at.display()));
            }
        }
        warnings
    }

    /// t2v's copy of each media model (the same folder layout), linked in whole once t2v marked it
    /// complete — unless aipro has its own copy. A link into t2v whose folder is gone goes; one the
    /// user pointed elsewhere stays. Links under a name aipro no longer knows go (never what they
    /// point at, never a real file: aipro's own downloads sit in the same folder).
    fn adopt_media(&self) -> Result<Vec<String>, String> {
        let t2v = self.home.join(".t2v/models");
        let media = self.models.join("media");
        let mut warnings = Vec::new();
        for e in MEDIA.iter() {
            let Some(m) = &e.media else { continue };
            let from = t2v.join(m.spec.spec.kind.as_str()).join(&e.id);
            let at = media.join(&e.id);
            let one = || {
                if own_copy(&at)? {
                    return Ok(());
                }
                if !is_link(&at) {
                    drop_links(&at)?; // an older layout's links
                }
                if exists(&from.join(".t2v-complete")) {
                    link(&from, &at)
                } else if links_into(&at, &t2v) {
                    fs::remove_file(&at).map_err(ioe(&at))
                } else {
                    Ok(())
                }
            };
            if let Err(err) = one() {
                warnings.push(format!("adopt {}: {err}", e.id));
            }
        }
        let known: HashSet<&str> = MEDIA.iter().map(|e| e.id.as_str()).collect();
        for d in entries(&media) {
            if known.contains(&*d.file_name().to_string_lossy()) {
                continue;
            }
            let (at, Ok(t)) = (d.path(), d.file_type()) else { continue };
            if t.is_symlink() {
                fs::remove_file(&at).map_err(ioe(&at))?;
            } else if t.is_dir() && !own_copy(&at)? {
                drop_links(&at)?;
            }
        }
        Ok(warnings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TempDir;

    fn write(p: &Path, b: &str) {
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, b).unwrap();
    }

    fn target(p: &Path) -> Option<PathBuf> {
        fs::read_link(p).ok()
    }

    #[test]
    fn links_theirs_never_touches_files() {
        let d = TempDir::new();
        let (home, models, oll) = (d.path().join("home"), d.path().join("aipro/models"), d.path().join("ollama"));
        let a = Adopt { ollama: vec![oll.clone()], ..Adopt::new(home.clone(), models.clone()) };
        // LM Studio (its default folder), two Ollama models (one with a vision adapter), one whose
        // weights are missing
        fs::create_dir_all(home.join(".lmstudio/models")).unwrap();
        let manifest = |path: &str, layers: &[(&str, &str)]| {
            let layers: Vec<Value> =
                layers.iter().map(|(t, d)| serde_json::json!({ "mediaType": t, "digest": d })).collect();
            write(&oll.join("manifests").join(path), &serde_json::json!({ "layers": layers }).to_string());
        };
        let model = "application/vnd.ollama.image.model";
        manifest(
            "registry.ollama.ai/library/qwen3/1.7b",
            &[(model, "sha256:aa"), ("application/vnd.ollama.image.projector", "sha256:bb")],
        );
        manifest("registry.ollama.ai/ns/tiny/latest", &[(model, "sha256:cc")]);
        manifest("registry.ollama.ai/library/gone/1b", &[(model, "sha256:dd")]);
        manifest("registry.ollama.ai/library/cloud/x", &[("application/vnd.ollama.image.template", "sha256:ee")]);
        for b in ["aa", "bb", "cc"] {
            write(&oll.join("blobs").join(format!("sha256-{b}")), b);
        }
        // in aipro's store already: a stale link, a real file, a user's link, aipro's own copies
        let ollama = models.join("ollama");
        fs::create_dir_all(ollama.join("old")).unwrap();
        symlink(d.path().join("nowhere"), ollama.join("old/old.gguf")).unwrap();
        write(&ollama.join("mine.gguf"), "mine");
        let (t2v, loras) = (home.join(".t2v/models"), models.join("loras"));
        write(&t2v.join("loras/a.safetensors"), "a");
        write(&t2v.join("loras/b.safetensors"), "t2v b");
        write(&t2v.join("loras/c.txt"), "c");
        write(&loras.join("b.safetensors"), "aipro b");
        fs::create_dir_all(&loras).unwrap();
        symlink(t2v.join("loras/gone.safetensors"), loras.join("gone.safetensors")).unwrap();
        symlink(d.path().join("user.safetensors"), loras.join("u.safetensors")).unwrap();
        let (m0, m1) = (&MEDIA[0], &MEDIA[1]);
        let kind = |e: &aipro_media::catalog::Entry| e.media.as_ref().unwrap().spec.spec.kind.as_str();
        write(&t2v.join(kind(m0)).join(&m0.id).join(".t2v-complete"), "");
        write(&t2v.join(kind(m1)).join(&m1.id).join(".t2v-complete"), "");
        let media = models.join("media");
        write(&media.join(&m1.id).join("model.safetensors"), "own");
        fs::create_dir_all(&media).unwrap();
        symlink(t2v.join("x"), media.join("unknown-model")).unwrap();

        let t0 = 1_000_000_000_000;
        assert_eq!(a.adopt(t0).unwrap(), Vec::<String>::new());
        assert_eq!(target(&models.join("lmstudio")), Some(home.join(".lmstudio/models")));
        let q = ollama.join("qwen3:1.7b");
        assert_eq!(target(&q.join("qwen3:1.7b.gguf")), Some(oll.join("blobs/sha256-aa")));
        assert_eq!(target(&q.join("mmproj-qwen3:1.7b.gguf")), Some(oll.join("blobs/sha256-bb")));
        assert_eq!(target(&ollama.join("ns_tiny:latest/ns_tiny:latest.gguf")), Some(oll.join("blobs/sha256-cc")));
        assert!(!ollama.join("gone:1b").exists() && !ollama.join("old").exists(), "broken links pruned");
        assert_eq!(fs::read_to_string(ollama.join("mine.gguf")).unwrap(), "mine");
        let files = a.ollama_files();
        assert_eq!(files.len(), 3);
        assert_eq!(files["ns/tiny:latest"], oll.join("blobs/sha256-cc").to_string_lossy());
        assert_eq!(target(&loras.join("a.safetensors")), Some(t2v.join("loras/a.safetensors")));
        assert_eq!(fs::read_to_string(loras.join("b.safetensors")).unwrap(), "aipro b");
        assert!(!loras.join("c.txt").exists() && fs::symlink_metadata(loras.join("gone.safetensors")).is_err());
        assert!(target(&loras.join("u.safetensors")).is_some(), "the user's link stays");
        assert_eq!(target(&media.join(&m0.id)), Some(t2v.join(kind(m0)).join(&m0.id)));
        assert_eq!(fs::read_to_string(media.join(&m1.id).join("model.safetensors")).unwrap(), "own");
        assert!(fs::symlink_metadata(media.join("unknown-model")).is_err());
        assert_eq!(fs::read_to_string(oll.join("blobs/sha256-aa")).unwrap(), "aa", "theirs untouched");

        // at most once a minute
        write(&t2v.join("loras/n.safetensors"), "n");
        fs::remove_dir_all(home.join(".lmstudio")).unwrap();
        a.adopt(t0 + 59_999).unwrap();
        assert!(!loras.join("n.safetensors").exists());
        a.adopt(t0 + 60_000).unwrap();
        assert!(target(&loras.join("n.safetensors")).is_some());
        assert!(fs::symlink_metadata(models.join("lmstudio")).is_err(), "LM Studio gone: its link goes");
    }

    #[test]
    fn lm_studio_setting_and_link_errors() {
        let d = TempDir::new();
        let (home, models) = (d.path().join("home"), d.path().join("models"));
        let a = Adopt { ollama: vec![], ..Adopt::new(home.clone(), models.clone()) };
        let elsewhere = d.path().join("lms");
        fs::create_dir_all(&elsewhere).unwrap();
        let s = serde_json::json!({ "downloadsFolder": elsewhere }).to_string();
        write(&home.join(".lmstudio/settings.json"), &s);
        a.adopt(1_000_000_000_000).unwrap();
        assert_eq!(target(&models.join("lmstudio")), Some(elsewhere));

        // a real file where a link would go: named, never replaced
        let b = Adopt { ollama: vec![], ..Adopt::new(home.clone(), d.path().join("m2")) };
        write(&d.path().join("m2/lmstudio"), "real");
        let e = b.adopt(1_000_000_000_000).unwrap_err();
        assert!(e.starts_with(&format!("{}: ", d.path().join("m2/lmstudio").display())), "{e}");
        assert_eq!(fs::read_to_string(d.path().join("m2/lmstudio")).unwrap(), "real");
    }
}

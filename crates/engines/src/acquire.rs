//! Models apps asked for by name, beyond aipro's own list: resolved on Hugging Face, checked
//! against this machine (memory, disk), then added to the catalog in `<home>/catalog.json` —
//! downloaded on first use like any catalog model.

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Duration;

use aipro_io::paths::{self, store_changed};
use aipro_media::catalog::{CATALOG, Entry, total_b};
use aipro_pick::acquire::{HfFile, cant_run, cant_store, choose_file, entry_of, parse_spec};
use serde_json::Value;

use crate::{NET, lock};

fn file() -> PathBuf {
    paths::home().join("catalog.json")
}

/// The models apps added (None: not read yet).
static ADDED: Mutex<Option<Vec<Entry>>> = Mutex::new(None);

/// aipro's own list, then the models apps added.
pub async fn entries() -> Vec<Entry> {
    if lock(&ADDED).is_none() {
        let added = match tokio::fs::read_to_string(file()).await {
            // a damaged list is set aside, not written over by the next model added
            Ok(s) => match serde_json::from_str(&s) {
                Ok(list) => list,
                Err(e) => {
                    let bad = file().with_extension("json.bad");
                    eprintln!("aipro: {}: {e}; kept as {}", file().display(), bad.display());
                    _ = tokio::fs::rename(file(), bad).await;
                    Vec::new()
                }
            },
            Err(_) => Vec::new(),
        };
        lock(&ADDED).get_or_insert(added);
    }
    CATALOG.iter().chain(lock(&ADDED).iter().flatten()).cloned().collect()
}

/// Free and total bytes of the disk holding aipro's models.
pub async fn disk() -> Result<(u64, u64), String> {
    let models = paths::models();
    let e = |e: std::io::Error| format!("{}: {e}", models.display());
    tokio::fs::create_dir_all(&models).await.map_err(e)?;
    let real = tokio::fs::canonicalize(&models).await.map_err(e)?;
    let c = std::ffi::CString::new(real.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
    tokio::task::spawn_blocking(move || {
        // SAFETY: a NUL-terminated path and a zeroed out-struct the call fills.
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statvfs(c.as_ptr(), &mut st) } != 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        let block = st.f_frsize as u64;
        Ok((st.f_bavail as u64 * block, st.f_blocks as u64 * block))
    })
    .await
    .map_err(|e| e.to_string())?
}

/// A Hugging Face repo's files at `revision`.
pub async fn list_repo(repo: &str, revision: &str) -> Result<Vec<HfFile>, String> {
    let url = format!("https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=true");
    let res = NET
        .get(url)
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .map_err(|e| format!("Hugging Face unreachable: {e}"))?;
    let status = res.status().as_u16();
    if status == 401 || status == 404 {
        return Err(format!("no public Hugging Face model {repo}"));
    }
    if !res.status().is_success() {
        return Err(format!("Hugging Face: HTTP {status}"));
    }
    let body: Vec<Value> = res.json().await.map_err(|e| format!("Hugging Face unreachable: {e}"))?;
    let size = |v: &Value| v.as_f64().filter(|x| x.is_finite() && *x >= 0.0).map_or(0, |x| x as u64);
    Ok(body
        .iter()
        .filter(|x| x["type"] == "file")
        .map(|x| HfFile {
            path: x["path"].as_str().unwrap_or("").into(),
            size_b: if x["lfs"]["size"].is_null() { size(&x["size"]) } else { size(&x["lfs"]["size"]) },
        })
        .collect())
}

/// The catalog entry for `spec`, added if new — or why this machine can't have it. `fit_b`: usable
/// GPU memory plus free RAM.
pub async fn acquire(spec: &str, who: &str, fit_b: u64) -> Result<Entry, String> {
    let sp = parse_spec(spec).ok_or_else(|| format!("\"{spec}\" is not a model aipro can fetch"))?;
    let files = list_repo(&sp.repo, "main").await?;
    let f = choose_file(&sp, &files)?;
    let e = entry_of(&sp.repo, f, &files)?;
    // the same model under another id (aipro's list names a repo its own way)
    let known = entries()
        .await
        .into_iter()
        .find(|x| x.engine == e.engine && (x.id == e.id || (e.snaps.is_some() && x.repo == e.repo)));
    if let Some(known) = known {
        // two repos may name a file alike: an app must not get the other's model unsaid
        if known.by.is_some() && !known.repo.eq_ignore_ascii_case(&e.repo) {
            return Err(format!("{} is here already from {}: aipro keeps one model of a name", known.id, known.repo));
        }
        return Ok(known);
    }
    if let Some(no) = cant_run(&e, total_b(&e), fit_b) {
        return Err(no);
    }
    let (free, size) = disk().await?;
    if let Some(no) = cant_store(total_b(&e), free, size) {
        return Err(no);
    }
    let by = Entry { by: Some(who.into()), ..e.clone() };
    // in memory and on disk in one step: two apps adding at once both stay
    tokio::task::spawn_blocking(move || {
        let mut added = lock(&ADDED);
        let list = added.get_or_insert_with(Vec::new);
        list.push(by);
        let json = serde_json::to_string_pretty(list).map_err(|e| e.to_string())?;
        let (path, tmp) = (file(), file().with_extension("json.part"));
        std::fs::write(&tmp, json)
            .and_then(|_| std::fs::rename(&tmp, &path))
            .map_err(|e| format!("{}: {e}", path.display()))
    })
    .await
    .map_err(|e| e.to_string())??;
    store_changed(); // engines list it at once
    Ok(e)
}

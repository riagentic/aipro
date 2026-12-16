//! TensorFold's full release for FITQ packs: the engine with its `lib/` (libtfgrammar for
//! structured output and tool calls, libjpeg-turbo 3.1.4.1 and libwebp 1.6.0 for JPEG and WebP
//! images). Fetched once, pinned and checked by SHA-256, unpacked under aipro's engines.

use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use aipro_io::paths;
use tokio::sync::Mutex;

use crate::download::{download, sha256_file, untar};
use crate::exists;

/// aktor-lab's TensorFold at commit 1b61bf0da with its libraries, as qwen-fitq publishes it.
const ARCHIVE: &str =
    "https://github.com/riagentic/qwen-fitq/releases/download/engine-1b61bf0da-full/tensorfold-native-linux-x64.tar.gz";
const ARCHIVE_SHA256: &str = "fc22775868ad4529549ae73ccf216384668c465a34de6d69b5260687921dff61";
/// The engine inside it; its libraries sit in `../lib`, where it looks for them itself.
const BIN: &str = "tensorfold-native-linux-x64/bin/tensorfold-native";

/// One fetch at a time.
static FETCH: Mutex<()> = Mutex::const_new(());

fn dir() -> PathBuf {
    paths::home().join("engines").join("fitq").join("engine").join("1b61bf0da-full")
}

/// The full engine, if it is here.
pub fn full_bin() -> PathBuf {
    dir().join(BIN)
}

/// The marker remembering that this engine binary's disk prompt-cache tier failed its
/// `ProbeUnmarked` probe with DFlash2 streams; retried only when the binary changes.
fn disk_marker() -> PathBuf {
    paths::home().join("engines").join("fitq").join("prompt-cache-disk-unsupported")
}

fn build_id(bin: &Path) -> String {
    let meta = std::fs::metadata(bin).ok();
    let len = meta.as_ref().map_or(0, |m| m.len());
    let mtime =
        meta.and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
    format!("{}:{len}:{mtime}", bin.display())
}

/// Whether this exact engine binary may be asked for NVMe conversation states.
pub(crate) fn disk_ok(bin: &Path) -> bool {
    std::fs::read_to_string(disk_marker()).map_or(true, |s| s.trim() != build_id(bin))
}

/// Remember the failed probe for this binary so the next load skips the disk tier.
pub(crate) fn remember_disk_bad(bin: &Path) {
    let marker = disk_marker();
    if let Some(dir) = marker.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let _ = std::fs::write(marker, build_id(bin));
}

/// The full engine, fetched when missing. Err: why it could not be had.
pub async fn fitq_full() -> Result<PathBuf, String> {
    let bin = full_bin();
    if exists(&bin).await {
        return Ok(bin);
    }
    let _one = FETCH.lock().await;
    if exists(&bin).await {
        return Ok(bin);
    }
    let dir = dir();
    tokio::fs::create_dir_all(&dir).await.map_err(|e| format!("{}: {e}", dir.display()))?;
    let tgz = dir.join("engine.tar.gz");
    download(ARCHIVE, &tgz, &|_, _| {}).await?;
    let t = tgz.clone();
    let got = tokio::task::spawn_blocking(move || sha256_file(&t)).await.map_err(|e| e.to_string())?;
    let got = got.map_err(|e| format!("TensorFold: {e}"))?;
    if got != ARCHIVE_SHA256 {
        let _ = tokio::fs::remove_file(&tgz).await;
        return Err(format!("TensorFold: the release's SHA-256 is {got}, not {ARCHIVE_SHA256}"));
    }
    // unpacked beside, then moved in whole: a cut unpack never passes for the engine
    let part = dir.join("unpack.part");
    let _ = tokio::fs::remove_dir_all(&part).await;
    untar(&tgz, &part).await?;
    let top = BIN.split('/').next().unwrap_or_default();
    tokio::fs::rename(part.join(top), dir.join(top)).await.map_err(|e| format!("TensorFold: {e}"))?;
    let _ = tokio::fs::remove_dir_all(&part).await;
    let _ = tokio::fs::remove_file(&tgz).await;
    Ok(bin)
}

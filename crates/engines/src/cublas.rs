//! NVIDIA's cuBLASLt 13, which TensorFold's image tower needs (`--vision`) and few machines have:
//! fetched once from NVIDIA's own wheel on PyPI (pinned, checked by SHA-256), the one library
//! taken out of it, the wheel deleted.

use std::io::Read as _;
use std::path::{Path, PathBuf};

use aipro_io::paths;
use sha2::{Digest, Sha256};
use tokio::sync::Mutex;

use crate::download::download;
use crate::exists;

/// `nvidia-cublas` 13.4.1.3, manylinux x86-64.
const WHEEL: &str = "https://files.pythonhosted.org/packages/e1/97/d483a41da34df5c88727c57319576967f6d7befba5028d70928d2999635e/nvidia_cublas-13.4.1.3-py3-none-manylinux_2_27_x86_64.whl";
const WHEEL_SHA256: &str = "a5917cb642cfb07f4a0231ee16aec7e2e0357d8cb8b1b78a0c9c68dba3e6afc7";
/// The one file the engine loads, as the wheel holds it.
const MEMBER: &str = "nvidia/cu13/lib/libcublasLt.so.13";
pub const LIB: &str = "libcublasLt.so.13";

/// One fetch at a time.
static FETCH: Mutex<()> = Mutex::const_new(());

fn dir() -> PathBuf {
    paths::home().join("engines").join("cublas-13.4.1.3")
}

/// The folder holding cuBLASLt 13, fetched when missing. Err: why it could not be had.
pub async fn cublas13() -> Result<PathBuf, String> {
    let dir = dir();
    if exists(dir.join(LIB)).await {
        return Ok(dir);
    }
    let _one = FETCH.lock().await;
    if exists(dir.join(LIB)).await {
        return Ok(dir);
    }
    tokio::fs::create_dir_all(&dir).await.map_err(|e| format!("{}: {e}", dir.display()))?;
    let wheel = dir.join("nvidia_cublas.whl");
    download(WHEEL, &wheel, &|_, _| {}).await?;
    let d = dir.clone();
    let out = tokio::task::spawn_blocking(move || unpack(&wheel, &d)).await.map_err(|e| e.to_string())?;
    let _ = tokio::fs::remove_file(dir.join("nvidia_cublas.whl")).await;
    out.map(|()| dir)
}

/// Check the wheel, then write its library beside it (through a `.part`, renamed when whole).
fn unpack(wheel: &Path, dir: &Path) -> Result<(), String> {
    let io = |e: std::io::Error| format!("cuBLAS: {e}");
    let mut f = std::fs::File::open(wheel).map_err(io)?;
    let mut h = Sha256::new();
    std::io::copy(&mut f, &mut h).map_err(io)?;
    let got: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if got != WHEEL_SHA256 {
        return Err(format!("cuBLAS: the wheel's SHA-256 is {got}, not {WHEEL_SHA256}"));
    }
    let mut zip = zip::ZipArchive::new(std::fs::File::open(wheel).map_err(io)?).map_err(|e| format!("cuBLAS: {e}"))?;
    let mut lib = zip.by_name(MEMBER).map_err(|e| format!("cuBLAS: {MEMBER}: {e}"))?;
    let part = dir.join(format!("{LIB}.part"));
    let mut out = std::fs::File::create(&part).map_err(io)?;
    std::io::copy(&mut (&mut lib).take(u64::MAX), &mut out).map_err(io)?;
    out.sync_all().map_err(io)?;
    std::fs::rename(&part, dir.join(LIB)).map_err(io)
}

/// `LD_LIBRARY_PATH` with `dir` first (the engine's loader looks there for cuBLASLt 13).
pub fn lib_path(dir: &Path, inherited: Option<&str>) -> String {
    match inherited.filter(|s| !s.is_empty()) {
        Some(rest) => format!("{}:{rest}", dir.display()),
        None => dir.display().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_library_folder_goes_first() {
        assert_eq!(lib_path(Path::new("/e/c"), None), "/e/c");
        assert_eq!(lib_path(Path::new("/e/c"), Some("")), "/e/c");
        assert_eq!(lib_path(Path::new("/e/c"), Some("/usr/x")), "/e/c:/usr/x");
    }
}

//! NVIDIA's cuBLAS 13: TensorFold's image tower needs cuBLASLt (`--vision`) and Basalt needs
//! both cuBLAS and cuBLASLt; few machines have them. Fetched once from NVIDIA's own wheel on
//! PyPI (pinned, checked by SHA-256), the libraries taken out of it, the wheel deleted. When the
//! machine already has a CUDA 13 toolkit or an app's copy, that folder is used before anything is
//! fetched.

use std::io::Read as _;
use std::path::{Path, PathBuf};

use aipro_io::paths;
use tokio::sync::Mutex;

use crate::download::{download, sha256_file};
use crate::exists;

/// `nvidia-cublas` 13.4.1.3, manylinux x86-64.
const WHEEL: &str = "https://files.pythonhosted.org/packages/e1/97/d483a41da34df5c88727c57319576967f6d7befba5028d70928d2999635e/nvidia_cublas-13.4.1.3-py3-none-manylinux_2_27_x86_64.whl";
const WHEEL_SHA256: &str = "a5917cb642cfb07f4a0231ee16aec7e2e0357d8cb8b1b78a0c9c68dba3e6afc7";
/// The files the engines load, as the wheel holds them.
const MEMBERS: [(&str, &str); 2] = [
    ("libcublasLt.so.13", "nvidia/cu13/lib/libcublasLt.so.13"),
    ("libcublas.so.13", "nvidia/cu13/lib/libcublas.so.13"),
];
pub const LIB: &str = "libcublasLt.so.13";
pub const LIB_CUBLAS: &str = "libcublas.so.13";

/// One fetch at a time.
static FETCH: Mutex<()> = Mutex::const_new(());

fn dir() -> PathBuf {
    paths::home().join("engines").join("cublas-13.4.1.3")
}

/// The folder holding cuBLASLt 13 (and cuBLAS 13), fetched when missing. Err: why it could not be had.
pub async fn cublas13() -> Result<PathBuf, String> {
    let dir = dir();
    if exists(dir.join(LIB)).await && exists(dir.join(LIB_CUBLAS)).await {
        return Ok(dir);
    }
    let _one = FETCH.lock().await;
    if exists(dir.join(LIB)).await && exists(dir.join(LIB_CUBLAS)).await {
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

/// A folder already holding both cuBLAS 13 libraries: aipro's own copy, llama.master's CUDA
/// toolkit, a system CUDA 13 toolkit, Ollama's or LM Studio's runtime. Nothing is fetched.
pub fn cublas13_dir() -> Option<PathBuf> {
    let has = |d: &Path| d.join(LIB).is_file() && d.join(LIB_CUBLAS).is_file();
    let home = std::env::home_dir().unwrap_or_else(|| ".".into());
    let mut dirs = vec![dir()];
    if let Ok(rd) = std::fs::read_dir(home.join(".llama-master/cache/toolchain")) {
        for e in rd.flatten() {
            if e.file_name().to_string_lossy().starts_with("cuda-13") {
                let p = e.path();
                dirs.extend([p.join("lib"), p.join("lib64"), p]);
            }
        }
    }
    if let Ok(rd) = std::fs::read_dir("/usr/local") {
        for e in rd.flatten() {
            if e.file_name().to_string_lossy().starts_with("cuda-13") {
                let p = e.path();
                dirs.extend([p.join("lib64"), p.join("lib"), p]);
            }
        }
    }
    dirs.extend([
        PathBuf::from("/usr/local/cuda/lib64"),
        PathBuf::from("/usr/local/cuda/lib"),
        PathBuf::from("/usr/local/lib/ollama/cuda_v13"),
        PathBuf::from("/opt/lmstudio/extensions/backends/vendor/linux-llama-cuda13-vendor-v1"),
    ]);
    dirs.into_iter().find(|d| has(d))
}

/// `LD_LIBRARY_PATH` for an engine that loads cuBLAS 13 dynamically (Basalt's prebuilt binary):
/// the folder holding it first, then the caller's own path. None when no folder has both.
pub fn cublas13_lib_path() -> Option<String> {
    let dir = cublas13_dir()?;
    let inherited = std::env::var("LD_LIBRARY_PATH").ok();
    Some(lib_path(&dir, inherited.as_deref()))
}

/// Check the wheel, then write its libraries beside it (through a `.part`, renamed when whole).
fn unpack(wheel: &Path, dir: &Path) -> Result<(), String> {
    let io = |e: std::io::Error| format!("cuBLAS: {e}");
    let got = sha256_file(wheel).map_err(io)?;
    if got != WHEEL_SHA256 {
        return Err(format!("cuBLAS: the wheel's SHA-256 is {got}, not {WHEEL_SHA256}"));
    }
    let mut zip = zip::ZipArchive::new(std::fs::File::open(wheel).map_err(io)?).map_err(|e| format!("cuBLAS: {e}"))?;
    for (name, member) in MEMBERS {
        let mut lib = zip.by_name(member).map_err(|e| format!("cuBLAS: {member}: {e}"))?;
        let part = dir.join(format!("{name}.part"));
        let mut out = std::fs::File::create(&part).map_err(io)?;
        std::io::copy(&mut (&mut lib).take(u64::MAX), &mut out).map_err(io)?;
        out.sync_all().map_err(io)?;
        std::fs::rename(&part, dir.join(name)).map_err(io)?;
    }
    Ok(())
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

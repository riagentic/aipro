//! A Python worker's source, on real disk. Python cannot read files packed
//! into aipro's binary, so each worker runs from a copy under its engine
//! folder — written at start, only the files that changed.

use std::io;
use std::path::{Path, PathBuf};

/// Writes `files` (path relative to `dest`, bytes) under `dest`, skipping
/// those already there unchanged; returns the path to run: `dest/entry`.
pub fn materialise(files: &[(&str, &[u8])], dest: &Path, entry: &str) -> io::Result<PathBuf> {
    for (rel, bytes) in files {
        let to = dest.join(rel);
        if std::fs::read(&to).is_ok_and(|b| b == *bytes) {
            continue;
        }
        if let Some(dir) = to.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&to, bytes)?;
    }
    Ok(dest.join(entry))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TempDir;

    #[test]
    fn writes_only_changes() {
        let d = TempDir::new();
        let files: &[(&str, &[u8])] = &[("main.py", b"print(1)"), ("pkg/util.py", b"x = 1")];
        let entry = materialise(files, d.path(), "main.py").unwrap();
        assert_eq!(entry, d.path().join("main.py"));
        assert_eq!(std::fs::read(d.path().join("pkg/util.py")).unwrap(), b"x = 1");
        let mtime = |p: &str| std::fs::metadata(d.path().join(p)).unwrap().modified().unwrap();
        let before = mtime("main.py");
        std::fs::write(d.path().join("pkg/util.py"), b"stale").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        materialise(files, d.path(), "main.py").unwrap();
        assert_eq!(mtime("main.py"), before);
        assert_eq!(std::fs::read(d.path().join("pkg/util.py")).unwrap(), b"x = 1");
    }
}

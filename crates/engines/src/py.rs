//! The Python workers' sources (`py/`, as the TS engines shipped them), built
//! into aipro. Python can't read them from the binary, so an engine writes
//! them to disk at start with `aipro_io::engine_src::materialise`.
use include_dir::{Dir, include_dir};

static PY: Dir = include_dir!("$CARGO_MANIFEST_DIR/py");

/// The files of `at` (a file or a folder under `py/`), each as (its path
/// relative to `at`'s folder, its bytes): `materialise`'s input.
#[allow(dead_code)] // the speech, forecast and media engines use it
pub(crate) fn files(at: &str) -> Vec<(&'static str, &'static [u8])> {
    if let Some(f) = PY.get_file(at) {
        let p = f.path().to_str().unwrap_or_default();
        return vec![(p.rsplit('/').next().unwrap_or(p), f.contents())];
    }
    let mut out = vec![];
    let mut dirs: Vec<&Dir> = PY.get_dir(at).into_iter().collect();
    while let Some(d) = dirs.pop() {
        dirs.extend(d.dirs());
        for f in d.files() {
            let p = f.path().to_str().unwrap_or_default();
            out.push((p.strip_prefix(at).unwrap_or(p).trim_start_matches('/'), f.contents()));
        }
    }
    out.sort_by_key(|(p, _)| *p);
    out
}

#[cfg(test)]
mod tests {
    use super::files;

    #[test]
    fn a_file_and_a_folder_list_as_materialise_takes_them() {
        assert_eq!(files("speech.py").iter().map(|f| f.0).collect::<Vec<_>>(), ["speech.py"]);
        let media = files("media");
        assert!(media.iter().any(|f| f.0 == "engine.py"));
        assert!(media.iter().any(|f| f.0 == "vendor/echomimic/src/wan_vae.py"));
        assert_eq!(media.len(), 23);
        assert!(files("nothing").is_empty());
    }
}

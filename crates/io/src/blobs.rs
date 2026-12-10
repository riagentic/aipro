//! Bytes between apps, through the app framework's content-addressed blob
//! store. An input may name a file as `blob:<id>` (a caller on another
//! machine has no shared path); every output file is published as a blob
//! too. Nothing in the store lives longer than `KEEP_MS` after aipro first
//! saw it. Blocking I/O (the store's own is): call from `spawn_blocking`.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use aipro_contract::{File, Input};

/// The blob store aipro uses (the framework's, e.g. aio-rs `Blobs`).
pub trait BlobStore {
    /// Blob `id`'s bytes; None when the store has no such blob.
    fn open(&self, id: &str) -> io::Result<Option<impl Read>>;
    /// Stores the bytes → their id.
    fn put(&self, bytes: impl Read, name: Option<&str>) -> io::Result<String>;
    /// Every blob id.
    fn list(&self) -> io::Result<Vec<String>>;
    fn delete(&self, id: &str) -> io::Result<bool>;
}

const KEEP_MS: u64 = 24 * 3_600_000;

/// 64 lowercase hex: a SHA-256, never a path.
fn blob_id(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// A copy in progress, under its own name in `inputs/`: gone on any failure. A store read that
/// fails midway or a full disk would else leave it there for good — nothing sweeps `inputs/` but
/// the blob ids it copied.
struct Part(PathBuf);

impl Drop for Part {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// `blob:<id>` → a local file with those bytes (`<home>/inputs/<id>`); anything else unchanged.
fn local(store: &impl BlobStore, inputs: &Path, r: &str) -> Result<String, String> {
    let Some(id) = r.strip_prefix("blob:").filter(|id| blob_id(id)) else { return Ok(r.to_string()) };
    let path = inputs.join(id);
    if !path.exists() {
        let e = |e: io::Error| format!("blob {id}: {e}");
        let mut src = store.open(id).map_err(e)?.ok_or_else(|| format!("no blob {id} — upload it first"))?;
        fs::create_dir_all(inputs).map_err(e)?;
        // its own: two requests may copy the same blob at once
        static N: AtomicU64 = AtomicU64::new(0);
        let tmp = inputs.join(format!("{id}.{}-{}.part", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        let _part = Part(tmp.clone()); // after the rename it names nothing: its drop is a no-op
        let mut f = fs::File::create(&tmp).map_err(e)?;
        io::copy(&mut src, &mut f).map_err(e)?;
        f.sync_all().map_err(e)?; // never a short file under the id after a crash
        fs::rename(&tmp, &path).map_err(e)?;
    }
    Ok(path.to_string_lossy().into_owned())
}

/// The input with every blob reference made a local path.
pub fn local_input(store: &impl BlobStore, home: &Path, i: &Input) -> Result<Input, String> {
    let inputs = home.join("inputs");
    let mut o = i.clone();
    // voice: a recording to imitate
    for f in [&mut o.image, &mut o.audio, &mut o.video, &mut o.voice].into_iter().flatten() {
        *f = local(store, &inputs, f)?;
    }
    for m in o.messages.iter_mut().flatten() {
        for r in m.images.iter_mut().flatten() {
            *r = local(store, &inputs, r)?;
        }
    }
    Ok(o)
}

/// Each output file, also as a blob a remote caller can fetch.
pub fn publish(store: &impl BlobStore, files: Vec<File>) -> Result<Vec<File>, String> {
    files
        .into_iter()
        .map(|mut f| {
            let name = f.path.rsplit('/').next().unwrap_or("");
            let e = |e: io::Error| format!("{}: {e}", f.path);
            f.blob = store.put(fs::File::open(&f.path).map_err(e)?, Some(name)).map_err(e)?;
            Ok(f)
        })
        .collect()
}

static LAST: AtomicU64 = AtomicU64::new(0);

/// Drop blobs (and their local copies) older than `KEEP_MS`. Cheap to call
/// often: works at most every 10 min. `now_ms`: Unix ms.
pub fn sweep_blobs(store: &impl BlobStore, home: &Path, now_ms: u64) -> Result<(), String> {
    if now_ms.saturating_sub(LAST.load(Ordering::Relaxed)) < 600_000 {
        return Ok(());
    }
    LAST.store(now_ms, Ordering::Relaxed);
    let run = home.join("run");
    let seen_file = run.join("blobs.json"); // id → first seen (ms)
    // unreadable: start over (every blob first seen now) rather than never sweep again
    let seen: BTreeMap<String, u64> =
        fs::read_to_string(&seen_file).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    let e = |e: io::Error| format!("blobs: {e}");
    let mut keep = BTreeMap::new();
    for id in store.list().map_err(e)? {
        let at = seen.get(&id).copied().unwrap_or(now_ms); // first seen now: uploads no call ever used, too
        if now_ms.saturating_sub(at) < KEEP_MS {
            keep.insert(id, at);
        } else {
            store.delete(&id).map_err(e)?;
            let _ = fs::remove_file(home.join("inputs").join(&id));
        }
    }
    fs::create_dir_all(&run).map_err(e)?;
    fs::write(&seen_file, serde_json::to_string(&keep).unwrap_or_default()).map_err(e)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TempDir;
    use aipro_contract::{Msg, Role};
    use std::cell::RefCell;

    #[derive(Default)]
    struct Mem(RefCell<BTreeMap<String, Vec<u8>>>);

    impl BlobStore for Mem {
        fn open(&self, id: &str) -> io::Result<Option<impl Read>> {
            Ok(self.0.borrow().get(id).cloned().map(io::Cursor::new))
        }
        fn put(&self, mut bytes: impl Read, _: Option<&str>) -> io::Result<String> {
            let mut b = Vec::new();
            bytes.read_to_end(&mut b)?;
            let id = format!("{:064x}", b.len());
            self.0.borrow_mut().insert(id.clone(), b);
            Ok(id)
        }
        fn list(&self) -> io::Result<Vec<String>> {
            Ok(self.0.borrow().keys().cloned().collect())
        }
        fn delete(&self, id: &str) -> io::Result<bool> {
            Ok(self.0.borrow_mut().remove(id).is_some())
        }
    }

    /// A copy that dies midway (a store read that fails, a full disk): nothing stays in `inputs/`.
    /// Leftover `.part` files are never swept — only the ids the sweep copies are.
    #[test]
    fn a_copy_that_fails_leaves_no_file() {
        struct Half(usize);
        impl Read for Half {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                match self.0 {
                    0 => {
                        self.0 = 1;
                        buf[..3].copy_from_slice(b"abc");
                        Ok(3)
                    }
                    _ => Err(io::Error::other("no space left on device")),
                }
            }
        }
        struct Bad;
        impl BlobStore for Bad {
            fn open(&self, _: &str) -> io::Result<Option<impl Read>> {
                Ok(Some(Half(0)))
            }
            fn put(&self, _: impl Read, _: Option<&str>) -> io::Result<String> {
                unreachable!()
            }
            fn list(&self) -> io::Result<Vec<String>> {
                Ok(vec![])
            }
            fn delete(&self, _: &str) -> io::Result<bool> {
                Ok(false)
            }
        }
        let d = TempDir::new();
        let id = format!("{:064x}", 7);
        let e = local(&Bad, &d.path().join("inputs"), &format!("blob:{id}")).unwrap_err();
        assert_eq!(e, format!("blob {id}: no space left on device"));
        let left: Vec<String> = fs::read_dir(d.path().join("inputs"))
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(left.is_empty(), "left behind: {left:?}");
    }

    #[test]
    fn inputs_publish_and_sweep() {
        let d = TempDir::new();
        let store = Mem::default();
        let id = store.put(&b"abc"[..], None).unwrap();
        let msg = Msg {
            role: Role::User,
            content: String::new(),
            images: Some(vec![format!("blob:{id}"), "/x.png".into()]),
            tool_calls: None,
            tool_call_id: None,
        };
        let i = Input {
            image: Some(format!("blob:{id}")),
            audio: Some("/a.wav".into()),
            messages: Some(vec![msg]),
            ..Input::default()
        };
        let o = local_input(&store, d.path(), &i).unwrap();
        let local = d.path().join("inputs").join(&id).to_string_lossy().into_owned();
        assert_eq!(o.image.as_deref(), Some(local.as_str()));
        assert_eq!(o.audio.as_deref(), Some("/a.wav"));
        assert_eq!(o.messages.unwrap()[0].images.as_deref(), Some(&[local.clone(), "/x.png".into()][..]));
        assert_eq!(fs::read(&local).unwrap(), b"abc");
        let missing = format!("blob:{}", "f".repeat(64));
        let e = local_input(&store, d.path(), &Input { video: Some(missing), ..Input::default() }).unwrap_err();
        assert_eq!(e, format!("no blob {} — upload it first", "f".repeat(64)));

        let out = d.path().join("out.bin");
        fs::write(&out, b"12345").unwrap();
        let f = File { path: out.to_string_lossy().into(), mime: "x".into(), blob: String::new(), meta: None };
        let published = publish(&store, vec![f]).unwrap();
        assert_eq!(published[0].blob, format!("{:064x}", 5));

        let t0 = 1_000_000_000_000;
        sweep_blobs(&store, d.path(), t0).unwrap();
        assert_eq!(store.list().unwrap().len(), 2);
        sweep_blobs(&store, d.path(), t0 + 1).unwrap(); // within 10 min: no work
        fs::write(d.path().join("run/blobs.json"), format!(r#"{{"{id}": {}}}"#, t0 - KEEP_MS)).unwrap();
        sweep_blobs(&store, d.path(), t0 + 600_000).unwrap();
        assert_eq!(store.list().unwrap(), [format!("{:064x}", 5)]);
        assert!(!Path::new(&local).exists());
    }
}

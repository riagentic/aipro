//! aipro's I/O foundation: where things live, supervised engine processes,
//! the hardware and runtime probe, blobs between apps, worker sources on
//! disk, other runtimes' models adopted, the OpenAI-compatible address.
//! Linux; no aio.

pub mod adopt;
pub mod blobs;
pub mod engine_src;
pub mod openai_server;
pub mod paths;
pub mod probe;
pub mod proc;

#[cfg(test)]
pub(crate) mod testing {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, Ordering};

    /// A fresh directory under the system temp dir, removed on drop.
    pub struct TempDir(PathBuf);

    impl TempDir {
        pub fn new() -> Self {
            static N: AtomicU32 = AtomicU32::new(0);
            let p = std::env::temp_dir().join(format!(
                "aipro-io-test-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&p).unwrap();
            TempDir(p)
        }
        pub fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

//! The remote cell's refresh: the door must not keep serving when other machines are not
//! allowed. Its own test binary, so `AIPRO_HOME` is this test's alone (never `~/.aipro`).
use std::path::PathBuf;

use aio::serde_json::json;
use aio::testing::TestCells;
use aipro::remote::{Remote, RemoteCalls};

/// aipro's home for this test, removed with it.
struct Home(PathBuf);

impl Home {
    fn new() -> Self {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("remote-home-{}", std::process::id()));
        _ = std::fs::remove_dir_all(&dir);
        // SAFETY: set before anything reads aipro's paths, in a test binary of its own.
        unsafe { std::env::set_var("AIPRO_HOME", &dir) };
        Self(dir)
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        // A door left up is ended with this process (its parent dies: PDEATHSIG).
        _ = std::fs::remove_dir_all(&self.0);
    }
}

/// An async method's end: at once when it ended in its first part, else once the effects settle.
fn end<R: serde::de::DeserializeOwned>(t: &mut TestCells, a: aio::Result<aio::Answer<R>>) -> aio::Result<R> {
    let mut a = a?;
    if let Some(r) = a.now() {
        return r;
    }
    t.settle();
    a.now().expect("answered once settled")
}

/// A door still up while the cell says other machines are not allowed (its shut could not stop
/// it, or a revoke reopened it) is shut by the refresh, not left serving: the cell's `allowed`
/// is what the door follows.
#[test]
fn a_door_still_up_when_remote_says_no_is_shut_by_the_refresh() {
    let home = Home::new();
    // The door's process, as far as the cell can tell: one that stays up until stopped.
    aipro::door::set_command(vec!["/bin/sleep".into(), "300".into()]);
    let mut t = TestCells::real_time();
    let r = t.cell::<Remote>();
    end(&mut t, r.allow(true)).unwrap();
    assert!(aipro::door::status().running, "the door is up");
    // The shut it left behind (or a revoke's reopen): not allowed, still up.
    t.reset(&r, json!({ "allowed": false }));
    assert!(aipro::door::status().running, "still up before the refresh");
    end(&mut t, r.refresh()).unwrap();
    assert!(!aipro::door::status().running, "the door outlived the shut");
    drop(home);
}

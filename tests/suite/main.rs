//! aipro's integration tests, one test binary (one link of aipro and aio, not one per file).
//! They share this process: a test that reads or writes aipro's home, or changes a process-wide
//! thing (links, the door's command, a registered stand-in), holds `aio::testing::exclusive()`.
use std::path::PathBuf;
use std::sync::Once;

mod cells;
mod compat;
mod door;
mod engine;
mod icon;
mod remote;
mod ui;

/// aipro's home for this test binary, never the user's: read once by `aipro_io::paths::home`.
fn sandbox() {
    static ONCE: Once = Once::new();
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("aipro-home-{}", std::process::id()));
    // SAFETY: set once, before any test reads aipro's paths.
    ONCE.call_once(|| unsafe { std::env::set_var("AIPRO_HOME", &dir) });
    assert_eq!(aipro_io::paths::home(), dir, "aipro's home is the test's");
}

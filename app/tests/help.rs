// `aipro --help`: the caller contract, printed before anything starts.
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[test]
fn help_prints_the_contract_and_starts_nothing() {
    let dir = std::env::temp_dir().join(format!("aipro-help-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for flag in ["--help", "-h"] {
        // A sandbox: were anything to start, it would show up here, never in the person's world.
        let mut child = Command::new(env!("CARGO_BIN_EXE_aipro"))
            .arg(flag)
            .env("AIORT_DATA", dir.join("data"))
            .env("XDG_RUNTIME_DIR", dir.join("run"))
            .env("AIO_APPS_DIR", dir.join("apps"))
            .env("AIPRO_OPENAI_PORT", "0")
            .env("AIPRO_DOOR_PORT", "0")
            .env_remove("DISPLAY")
            .env_remove("WAYLAND_DISPLAY")
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let t0 = Instant::now();
        while child.try_wait().unwrap().is_none() {
            if t0.elapsed() > Duration::from_secs(10) {
                _ = child.kill();
                panic!("{flag}: still running");
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success(), "{flag}: {:?}", out.status);
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(text.starts_with("# aipro — the local AI provider for aio apps\n"), "{flag}");
        assert!(text.contains("## Answers — always one of these"), "{flag}");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "{flag}: nothing started");
    }
    std::fs::remove_dir(&dir).unwrap();
}

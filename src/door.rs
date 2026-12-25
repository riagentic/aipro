//! The door to other machines (aio's `src/server/door.server.ts`): its process, and the keys of
//! the remote apps it lets in (aipro's own file: hashes only, owner-only).
//!
//! aipro runs the door as its own process, the same program with `--door` ([`serve`]), supervised
//! as an engine is: its own process group, ended with aipro even on a crash, its pid file `door`
//! reaped at aipro's start.
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard, OnceLock};

use aipro_io::proc::{GRACE, Proc, Spawn, failure_from_log};
use aipro_sched::remote::{Key, RemoteApp, bad_name};

mod io;
mod serve;

pub use serve::{Door, allowed, serve};

static DOOR: LazyLock<Proc> = LazyLock::new(|| Proc::new("door", aipro_io::paths::run(), None));
/// Why the last open could not start it (empty: it could).
static FAILED: Mutex<String> = Mutex::new(String::new());
static COMMAND: OnceLock<Vec<String>> = OnceLock::new();
/// aipro is stopping: the door stays shut (a refresh in flight would reopen it, outliving aipro).
static SHUT: AtomicBool = AtomicBool::new(false);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// How to start the door, instead of this program with `--door` (a test: its own binary).
pub fn set_command(argv: Vec<String>) {
    _ = COMMAND.set(argv);
}

fn command() -> Result<Vec<String>, String> {
    match COMMAND.get() {
        Some(argv) if !argv.is_empty() => Ok(argv.clone()),
        _ => {
            let exe = std::env::current_exe().map_err(|e| format!("the door: {e}"))?;
            Ok(vec![exe.display().to_string(), "--door".into()])
        }
    }
}

/// Is the door up, and why not when it should be.
pub struct Status {
    pub running: bool,
    pub note: String,
}

/// Start the door on `port`: its own aio app, none of aipro's `AIORT_*` (its data, its port),
/// told where aipro's data is (its blobs, its local door).
pub async fn open(port: u16) {
    if SHUT.load(Ordering::SeqCst) || DOOR.running() {
        return;
    }
    let started = async {
        let argv = command()?;
        let data = aio::paths::app_dirs().map_err(|e| format!("the door: {e}"))?.data;
        let mut env: Vec<(String, String)> = std::env::vars_os()
            .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
            .filter(|(k, _)| !k.starts_with("AIORT_"))
            .collect();
        env.push(("AIPRO_DOOR_PORT".into(), port.to_string()));
        env.push(("AIPRO_DATA".into(), data.display().to_string()));
        DOOR.start(&argv[0], &argv[1..], Spawn { env, clear_env: true, ..Spawn::default() }).await
    };
    *lock(&FAILED) = started.await.err().unwrap_or_default();
    // shut while it started: it goes
    if SHUT.load(Ordering::SeqCst) {
        close().await;
    }
}

pub async fn close() {
    DOOR.stop(GRACE).await;
}

/// Close the door for good: aipro is stopping.
pub async fn shut() {
    SHUT.store(true, Ordering::SeqCst);
    close().await;
}

pub fn status() -> Status {
    let running = DOOR.running();
    let failed = lock(&FAILED).clone();
    let note = match DOOR.exit_code() {
        _ if running => String::new(),
        _ if !failed.is_empty() => failed,
        // 143: ended by SIGTERM (closed)
        Some(code) if code != 0 && code != 143 => {
            let why = failure_from_log(&DOOR.log());
            if why.is_empty() { format!("the door exited (code {code})") } else { why }
        }
        _ => String::new(),
    };
    Status { running, note }
}

/// This machine's LAN addresses (IPv4), for the address remote apps use.
pub fn lan_addresses() -> Vec<String> {
    aio::tls::interfaces().into_iter().filter(|(a, _)| !a.is_loopback()).map(|(a, _)| a.to_string()).collect()
}

/// Where the door's TLS root is (`root.pem`: remote apps trust it).
pub fn cert_dir() -> String {
    aio::paths::tool_home().join("tls").display().to_string()
}

/// The keys on file. Err: a file that is there and cannot be read — never taken for none, which
/// the next write would make true.
async fn read(path: &Path) -> Result<Vec<Key>, String> {
    let e = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    match tokio::fs::read_to_string(path).await {
        Ok(text) => aio::serde_json::from_str(&text).map_err(|x| e(&x)),
        Err(x) if x.kind() == std::io::ErrorKind::NotFound => Ok(vec![]),
        Err(x) => Err(e(&x)),
    }
}

/// Read and written by its owner alone.
fn owner_only() -> std::fs::Permissions {
    std::os::unix::fs::PermissionsExt::from_mode(0o600)
}

async fn write(path: &Path, keys: &[Key]) -> Result<(), String> {
    let text = aio::serde_json::to_string_pretty(keys).map_err(|e| e.to_string())?;
    let e = |e: std::io::Error| format!("{}: {e}", path.display());
    if let Some(dir) = path.parent() {
        tokio::fs::create_dir_all(dir).await.map_err(e)?;
    }
    let tmp = path.with_extension("part");
    tokio::fs::write(&tmp, text).await.map_err(e)?;
    tokio::fs::set_permissions(&tmp, owner_only()).await.map_err(e)?;
    tokio::fs::rename(&tmp, path).await.map_err(e)
}

fn shown(keys: Vec<Key>) -> Vec<RemoteApp> {
    keys.into_iter().map(|k| RemoteApp { app: k.app, at: k.at }).collect()
}

/// The remote apps that hold a key (never the hashes).
pub async fn remote_apps() -> Vec<RemoteApp> {
    shown(read(&aipro_io::paths::remote_keys()).await.unwrap_or_default())
}

/// Keep `app`'s key, by its hash (the key itself never reaches aipro). A second key for the same
/// app replaces the first.
pub async fn issue(app: String, hash: String, at: u64) -> Result<Vec<RemoteApp>, String> {
    issue_at(&aipro_io::paths::remote_keys(), app, hash, at).await
}

async fn issue_at(path: &Path, app: String, hash: String, at: u64) -> Result<Vec<RemoteApp>, String> {
    if let Some(no) = bad_name(&app) {
        return Err(no);
    }
    let mut keys: Vec<Key> = read(path).await?.into_iter().filter(|k| k.app != app).collect();
    keys.push(Key { app, hash, at });
    write(path, &keys).await?;
    Ok(shown(keys))
}

/// Revoke `app`'s key: the door refuses it within 2 s.
pub async fn revoke(app: String) -> Result<Vec<RemoteApp>, String> {
    revoke_at(&aipro_io::paths::remote_keys(), app).await
}

async fn revoke_at(path: &Path, app: String) -> Result<Vec<RemoteApp>, String> {
    let keys: Vec<Key> = read(path).await?.into_iter().filter(|k| k.app != app).collect();
    write(path, &keys).await?;
    Ok(shown(keys))
}

#[cfg(test)]
mod tests {
    use super::*;
    use aipro_sched::remote::{app_of, hash_key};
    use std::os::unix::fs::PermissionsExt;

    /// A directory removed with everything in it when the test ends or fails.
    struct Gone(std::path::PathBuf);

    impl Drop for Gone {
        fn drop(&mut self) {
            _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[tokio::test]
    async fn keys_are_kept_by_hash_owner_only_one_per_app() {
        let dir = Gone(aio::paths::short_temp().join(format!("aipro-door-keys-{}", std::process::id())));
        let path = dir.0.join("remote-keys.json");
        let (a, b, c) = ("a".repeat(64), "b".repeat(64), "c".repeat(64));
        assert!(issue_at(&path, "isay".into(), hash_key(&a), 1).await.unwrap_err().contains("<app>@<machine>"));
        assert!(!path.exists(), "a refused name writes nothing");
        issue_at(&path, "isay@laptop".into(), hash_key(&a), 1).await.unwrap();
        let apps = issue_at(&path, "gn@desk".into(), hash_key(&b), 2).await.unwrap();
        assert_eq!(apps, [RemoteApp { app: "isay@laptop".into(), at: 1 }, RemoteApp { app: "gn@desk".into(), at: 2 }]);
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains(&a) && text.contains(&hash_key(&a)), "the hash, never the key");
        // A new key for the same app replaces its first.
        issue_at(&path, "isay@laptop".into(), hash_key(&c), 3).await.unwrap();
        let keys = read(&path).await.unwrap();
        assert_eq!((app_of(&keys, &a), app_of(&keys, &c).as_deref()), (None, Some("isay@laptop")));
        assert_eq!(revoke_at(&path, "isay@laptop".into()).await.unwrap(), [RemoteApp { app: "gn@desk".into(), at: 2 }]);
        assert_eq!(app_of(&read(&path).await.unwrap(), &c), None, "revoked");
        std::fs::write(&path, "[,]").unwrap();
        assert!(issue_at(&path, "isay@laptop".into(), hash_key(&a), 4).await.is_err(), "damaged: not none");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "[,]", "and not written over");
    }
}

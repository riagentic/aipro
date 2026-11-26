//! The door to other machines (aio's `src/server/door.server.ts`): its process, and the keys of
//! the remote apps it lets in (aipro's own file: hashes only, owner-only).
//!
//! door: the door process (`aipro --door`, its own aio app on a TLS port) is a later step of the
//! port. Until it lands, opening it says so instead of opening anything; the keys are kept as
//! aio's aipro keeps them, so the door finds them when it comes.
use aipro_sched::remote::{Key, RemoteApp, bad_name};

/// Why the door is not up.
pub const NOT_YET: &str = "the door to other machines is not ported to aio-rs yet";

/// Is the door up, and why not when it should be.
pub struct Status {
    pub running: bool,
    pub note: String,
}

pub async fn open(_port: u16) {}

pub async fn close() {}

pub fn status() -> Status {
    Status { running: false, note: NOT_YET.into() }
}

/// This machine's LAN addresses (IPv4), for the address remote apps use.
pub fn lan_addresses() -> Vec<String> {
    vec![]
}

/// Where the door keeps its self-signed certificate (remote apps trust it).
pub fn cert_dir() -> String {
    aio::paths::user_home().join(".aipro-remote/data/tls").display().to_string()
}

async fn read() -> Vec<Key> {
    let text = tokio::fs::read_to_string(aipro_io::paths::remote_keys()).await.unwrap_or_default();
    aio::serde_json::from_str(&text).unwrap_or_default()
}

/// Read and written by its owner alone.
fn owner_only() -> std::fs::Permissions {
    std::os::unix::fs::PermissionsExt::from_mode(0o600)
}

async fn write(keys: &[Key]) -> Result<(), String> {
    let path = aipro_io::paths::remote_keys();
    let text = aio::serde_json::to_string_pretty(keys).map_err(|e| e.to_string())?;
    let e = |e: std::io::Error| format!("{}: {e}", path.display());
    tokio::fs::create_dir_all(aipro_io::paths::home()).await.map_err(e)?;
    let tmp = path.with_extension("part");
    tokio::fs::write(&tmp, text).await.map_err(e)?;
    tokio::fs::set_permissions(&tmp, owner_only()).await.map_err(e)?;
    tokio::fs::rename(&tmp, &path).await.map_err(e)
}

/// The remote apps that hold a key (never the hashes).
pub async fn remote_apps() -> Vec<RemoteApp> {
    read().await.into_iter().map(|k| RemoteApp { app: k.app, at: k.at }).collect()
}

/// Keep `app`'s key, by its hash (the key itself never reaches aipro). A second key for the same
/// app replaces the first.
pub async fn issue(app: String, hash: String, at: u64) -> Result<Vec<RemoteApp>, String> {
    if let Some(no) = bad_name(&app) {
        return Err(no);
    }
    let mut keys: Vec<Key> = read().await.into_iter().filter(|k| k.app != app).collect();
    keys.push(Key { app, hash, at });
    write(&keys).await?;
    Ok(remote_apps().await)
}

/// Revoke `app`'s key: the door refuses it within 2 s.
pub async fn revoke(app: String) -> Result<Vec<RemoteApp>, String> {
    let keys: Vec<Key> = read().await.into_iter().filter(|k| k.app != app).collect();
    write(&keys).await?;
    Ok(remote_apps().await)
}

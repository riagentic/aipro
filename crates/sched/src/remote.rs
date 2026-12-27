//! Apps on other machines — who may call, and as whom.
//!
//! They reach aipro through its door: a separate, exposed aio app that holds one key per remote app
//! and hands each call on to aipro as a proven local peer. aipro's own window and local apps never
//! need a key.

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::sync::LazyLock;

/// The door's appId — the one local peer that may speak for remote apps.
pub const DOOR: &str = "aipro-remote";

/// A remote app's name: `<app>@<machine>` — always with the "@", so it can never pass for a local
/// app.
pub static REMOTE_NAME: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[a-z0-9][a-z0-9._-]{0,47}@[a-z0-9][a-z0-9._-]{0,47}$").expect("a valid pattern"));

/// Why `name` can't be a remote app's name, or `None`.
pub fn bad_name(name: &str) -> Option<String> {
    (!REMOTE_NAME.is_match(name))
        .then(|| r#"name it <app>@<machine> — lowercase letters, digits, . _ - (e.g. "isay@laptop")"#.into())
}

pub fn is_remote(who: &str) -> bool {
    REMOTE_NAME.is_match(who)
}

/// A remote app's key, as the door keeps it: the hash only.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Key {
    pub app: String,
    pub hash: String,
    pub at: u64,
}

/// What the panel shows of a key: never the hash.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct RemoteApp {
    pub app: String,
    pub at: u64,
}

/// Lowercase hex. A fresh key is `hex` of 32 random bytes (the caller's CSPRNG: this crate is pure).
pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// A key's SHA-256, hex.
pub fn hash_key(key: &str) -> String {
    hex(&Sha256::digest(key.as_bytes()))
}

/// The app a presented key belongs to, or `None`. Compares hashes in constant time; a key is 64
/// hex chars or it is not one. The last match wins.
pub fn app_of(keys: &[Key], presented: &str) -> Option<String> {
    if presented.len() != 64 || !presented.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let h = hash_key(presented);
    let mut found = None;
    for k in keys {
        let mut diff = k.hash.len() ^ h.len();
        for (i, c) in h.bytes().enumerate() {
            diff |= usize::from(k.hash.as_bytes().get(i).copied().unwrap_or(0) ^ c);
        }
        if diff == 0 {
            found = Some(k.app.clone());
        }
    }
    found
}

/// The broker methods an app may call — locally, or through the door.
pub const CLIENT: &[&str] = &[
    "capabilities",
    "models",
    "ask",
    "connect",
    "open",
    "beatSession",
    "close",
    "run",
    "beat",
    "release",
    "cancel",
    "pause",
    "tokens",
    "download",
    "loras",
    "addLora",
    "removeLora",
];

/// `who` must be the caller itself: the first argument of these.
const AS_WHO: &[&str] = &["ask", "connect", "open"];

/// A proven caller: its appId and role (`None`: the panel or an unproven local caller).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct User<'a> {
    pub id: &'a str,
    pub role: Option<&'a str>,
}

/// May `user` call `name`(args) on a broker? An app (proven locally, or by its key at the door):
/// the client methods, as itself. The door: the client methods for remote apps only, and ending a
/// remote app's leases. No arguments = `describe()` asking what it may call. The panel and
/// unproven local callers (no user) pass.
pub fn caller_may(user: Option<User>, name: &str, args: &[Value]) -> bool {
    let first = args.first().map(|a| a.as_str());
    match user.map(|u| (u.id, u.role)) {
        Some((id, Some("app"))) => {
            CLIENT.contains(&name) && (!AS_WHO.contains(&name) || first.is_none_or(|a| a == Some(id)))
        }
        Some((_, Some("door"))) => {
            let remote = first.is_none_or(|a| a.is_some_and(is_remote));
            (CLIENT.contains(&name) && (!AS_WHO.contains(&name) || remote))
                || (matches!(name, "dropApp" | "dropQueued") && remote)
        }
        u => u.and_then(|(_, r)| r).is_none_or(str::is_empty),
    }
}

/// May `user` touch app `who`'s requests (`cancel`, `pause`)? An app its own, the door remote
/// apps', the panel and unproven local callers (no role) any, any other role none.
pub fn may_touch(user: Option<User>, who: &str) -> bool {
    match user.map(|u| (u.id, u.role)) {
        Some((id, Some("app"))) => who == id,
        Some((_, Some("door"))) => is_remote(who),
        u => u.and_then(|(_, r)| r).is_none_or(str::is_empty),
    }
}

/// At the door, only a remote app (by its key) calls — as itself.
pub fn at_door(user: Option<User>, name: &str, args: &[Value]) -> bool {
    user.is_some_and(|u| u.role == Some("app")) && caller_may(user, name, args)
}

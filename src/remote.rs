//! remote: apps on other machines. The door open or shut, and one key per
//! remote app (aipro keeps only each key's hash; the panel makes the key and
//! shows it once). Off by default. The panel's alone.
use std::sync::atomic::{AtomicBool, Ordering};

use aio::prelude::*;
use aipro_sched::remote::{RemoteApp, bad_name};

use crate::door;

pub const DEFAULT_PORT: u16 = 7843;

#[aio::cell(persist, shared, log_changes, custom_default, id = "remote", visible = remote_for, diagnostics = false)]
#[serde(rename_all = "camelCase")]
pub struct Remote {
    /// The user let other machines in.
    pub allowed: bool,
    pub port: u16,
    #[transient]
    pub apps: Vec<RemoteApp>,
    /// The door is up.
    #[transient]
    pub running: bool,
    /// Why it is not, when it should be.
    #[transient]
    pub note: String,
    /// This machine's LAN addresses.
    #[transient]
    pub addresses: Vec<String>,
    /// The door's TLS certificate, for remote apps to trust.
    #[transient]
    pub cert_dir: String,
}

impl Default for Remote {
    fn default() -> Self {
        Self {
            allowed: false,
            port: DEFAULT_PORT,
            apps: vec![],
            running: false,
            note: String::new(),
            addresses: vec![],
            cert_dir: String::new(),
        }
    }
}

/// The panel's alone: not an app's, not the door's.
fn remote_for(r: &Remote, who: &Caller) -> Remote {
    if who.role.is_some() { Remote::default() } else { r.clone() }
}

/// The door as it is now.
#[aio::data]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Seen {
    pub running: bool,
    pub note: String,
    pub apps: Vec<RemoteApp>,
    pub addresses: Vec<String>,
    pub cert_dir: String,
}

/// The door as the refresh loop left it: whether it was seen up. A door that came up and then
/// went is opened again (a crash); one that never came up is left to the person — its note says
/// why, and starting it every 2 s would only fill the log.
static UP: AtomicBool = AtomicBool::new(false);

/// Whether the door is opened now: it should be up and is not, and either it came up before and
/// went, or the last try left no reason it could not start. Pure.
fn needs_open(running: bool, note: &str, up: bool) -> bool {
    !running && (up || note.is_empty())
}

/// The door should be up and is not (crashed, port taken): try again, then say how it is.
async fn look(reopen: Option<u16>) -> Seen {
    let st = door::status();
    if st.running {
        UP.store(true, Ordering::Relaxed);
    } else if needs_open(st.running, &st.note, UP.load(Ordering::Relaxed))
        && let Some(port) = reopen
    {
        UP.store(false, Ordering::Relaxed); // one try per crash
        door::open(port).await;
    }
    let st = door::status();
    Seen {
        running: st.running,
        note: st.note,
        apps: door::remote_apps().await,
        addresses: door::lan_addresses(),
        cert_dir: door::cert_dir(),
    }
}

impl Remote {
    /// The keys as they are now, or why they could not be kept (the panel shows it).
    fn keys(&mut self, apps: Result<Vec<RemoteApp>, String>) {
        match apps {
            Ok(apps) => self.apps = apps,
            Err(e) => self.note = e,
        }
    }
}

#[aio::methods]
impl Remote {
    #[every("2s")]
    #[mode(first)]
    pub async fn refresh(&mut self, cx: &Cx) -> aio::Result {
        let s: Seen = look(self.allowed.then_some(self.port)).await;
        // shut while a revoke reopened it: it stays shut
        if !self.allowed && s.running {
            cx.run(Effect::new("close", |_: Handle<Remote>| door::close()));
        }
        self.running = s.running;
        self.note = if self.allowed { s.note } else { String::new() };
        self.apps = s.apps;
        self.addresses = s.addresses;
        self.cert_dir = s.cert_dir;
        Ok(())
    }

    /// Open or shut the door to other machines.
    pub async fn allow(&mut self, on: bool) -> aio::Result {
        self.allowed = on;
        let port = self.port;
        let running: bool = async move {
            match on {
                true => door::open(port).await,
                false => door::close().await,
            }
            door::status().running
        }
        .await;
        self.running = running;
        self.note = String::new();
        Ok(())
    }

    /// The door's port (reopened when allowed).
    pub async fn set_port(&mut self, port: u16) -> aio::Result {
        ensure!(port >= 1024, "a port from 1024 to 65535");
        self.port = port;
        if self.allowed {
            async move {
                door::close().await;
                door::open(port).await;
            }
            .await;
        }
        Ok(())
    }

    /// A remote app's key, by its hash (the panel made the key and shows it once). A second key
    /// for the same app replaces the first.
    pub async fn add_app(&mut self, cx: &Cx, app: String, hash: String) -> aio::Result {
        if let Some(no) = bad_name(&app) {
            reject!("{no}");
        }
        ensure!(hash.len() == 64 && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')), "a key hash");
        let apps: Result<Vec<RemoteApp>, String> = door::issue(app, hash, cx.now() as u64).await;
        self.keys(apps);
        Ok(())
    }

    /// Revoke: the key stops working, and its live connection ends.
    pub async fn remove_app(&mut self, app: String) -> aio::Result {
        let reopen = self.allowed.then_some(self.port);
        let apps: Result<Vec<RemoteApp>, String> = async move {
            let apps = door::revoke(app).await?;
            if let Some(port) = reopen {
                door::close().await; // drops every connection; the others reconnect
                door::open(port).await;
            }
            Ok(apps)
        }
        .await;
        self.keys(apps);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A crashed door leaves a note ("the door exited (code 101)" — `door::status`), and the note
    /// used to stop it ever being opened again: remote apps were cut off until someone toggled it.
    #[test]
    fn a_door_that_crashed_is_opened_again_once() {
        // the first start, and a door that was shut: opened
        assert!(needs_open(false, "", false));
        // a start that never came up (its reason is in the note): not tried again
        assert!(!needs_open(false, "the door exited (code 1)", false));
        // it came up and then crashed: opened again, though the crash left a note
        assert!(needs_open(false, "the door exited (code 101)", true));
        assert!(needs_open(false, "the address is in use", true));
        // already up: nothing to do
        assert!(!needs_open(true, "", false) && !needs_open(true, "the door exited (code 1)", true));
    }
}

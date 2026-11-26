//! remote: apps on other machines. The door open or shut, and one key per
//! remote app (aipro keeps only each key's hash; the panel makes the key and
//! shows it once). Off by default. The panel's alone.
use aipro_sched::remote::RemoteApp;

pub const DEFAULT_PORT: u16 = 7843;

#[aio::cell(persist, shared, custom_default, id = "remote")]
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

#[aio::methods]
#[allow(unused_variables, reason = "stubs: the cell port fills them")]
impl Remote {
    // stubs: panel calls
    /// Open or shut the door to other machines. Async in aio.
    pub fn allow(&mut self, on: bool) -> aio::Result {
        aio::reject!("not ported yet")
    }

    /// The door's port (reopened when allowed). Async in aio.
    pub fn set_port(&mut self, port: u16) -> aio::Result {
        aio::reject!("not ported yet")
    }

    /// A key for a remote app: its hash only (the panel shows the key once). Async in aio.
    pub fn add_app(&mut self, app: String, hash: String) -> aio::Result {
        aio::reject!("not ported yet")
    }

    /// Revoke: the key stops working, and its live connection ends. Async in aio.
    pub fn remove_app(&mut self, app: String) -> aio::Result {
        aio::reject!("not ported yet")
    }
}

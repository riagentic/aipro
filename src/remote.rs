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
impl Remote {}

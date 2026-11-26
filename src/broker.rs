//! broker: the door aio apps call (capabilities · connect → lease · run ·
//! cancel · release). Every request is one live record (queued → active →
//! done | failed | cancelled, or refused) with progress. Monitoring keeps
//! metadata only, never prompt or response content.
use std::collections::BTreeMap;

use aipro_contract::{Lease, Req, Session};
use aipro_sched::load::Load;
use aipro_sched::priority::{NO_SHARE, Share};
use aipro_sched::rank::{NO_POLICY, Policy};

/// One day, ms: the longest a request may queue by default.
pub const DAY_MS: u64 = 86_400_000;

/// What aipro counted of one caller app.
#[aio::data]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AppStat {
    pub id: String,
    pub first: u64,
    pub last: u64,
    pub done: u64,
    pub refused: u64,
    pub failed: u64,
}

#[aio::cell(persist, shared, custom_default, id = "broker", version = 8)]
#[serde(rename_all = "camelCase")]
pub struct Broker {
    pub apps: BTreeMap<String, AppStat>,
    #[transient]
    pub leases: Vec<Lease>,
    /// Pipelines: models held together while they live.
    #[transient]
    pub sessions: Vec<Session>,
    /// Newest last; finished ones trimmed to [`KEEP`].
    pub reqs: Vec<Req>,
    /// Run time of trimmed requests per minute, the last hour (Overview).
    pub load: Load,
    pub max_parallel: u32,
    /// Longest a request may queue (Settings); then it is dropped.
    pub max_wait_ms: u64,
    /// The user's app order, pauses, solo.
    pub policy: Policy,
    /// Whose turn it is among waiting apps (not kept on restart).
    #[transient]
    pub share: Share,
    /// Model id → how long its load takes here (measured).
    pub load_ms: BTreeMap<String, u64>,
}

/// Finished requests listed (the Requests tab): every change resends the
/// panel's view, and 300 pushed ~1.2 MB/s to each window under bursts.
pub const KEEP: usize = 100;

impl Default for Broker {
    fn default() -> Self {
        Self {
            apps: BTreeMap::new(),
            leases: vec![],
            sessions: vec![],
            reqs: vec![],
            load: Load::new(),
            max_parallel: 4,
            max_wait_ms: DAY_MS,
            policy: NO_POLICY,
            share: NO_SHARE,
            load_ms: BTreeMap::new(),
        }
    }
}

#[aio::methods]
#[allow(unused_variables, reason = "stubs: the cell port fills them")]
impl Broker {
    // stubs: panel calls
    /// Cancel a live request (a queued one is dropped); false: none such. Async in aio.
    pub fn cancel(&mut self, id: String) -> aio::Result<bool> {
        aio::reject!("not ported yet")
    }

    /// Move an app up (-1) or down (+1) the user's order.
    pub fn move_app(&mut self, id: String, dir: isize) -> aio::Result {
        aio::reject!("not ported yet")
    }

    /// Pause / resume an app: paused, it gets no new work.
    pub fn pause_app(&mut self, id: String, on: bool) -> aio::Result {
        aio::reject!("not ported yet")
    }

    /// Serve only this app (None: everyone again).
    pub fn solo_app(&mut self, id: Option<String>) -> aio::Result {
        aio::reject!("not ported yet")
    }

    /// Drop an app from the list (it comes back, last, when it calls again).
    pub fn forget_app(&mut self, id: String) -> aio::Result {
        aio::reject!("not ported yet")
    }

    pub fn set_max_wait(&mut self, ms: u64) -> aio::Result {
        aio::reject!("not ported yet")
    }

    /// Move a queued request to the front (+1) or behind the others (-1).
    pub fn reorder(&mut self, id: String, dir: isize) -> aio::Result {
        aio::reject!("not ported yet")
    }

    /// Drop every finished request from the list.
    pub fn clear_done(&mut self) -> aio::Result {
        aio::reject!("not ported yet")
    }
}

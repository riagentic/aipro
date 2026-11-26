//! Where a decision about a model is made, it says so here; the pool's refresh moves these into
//! `pool.events` with the loads and unloads it sees (`aipro_pick::events`).

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

use aipro_pick::events::{Ev, EvKind};

use crate::{lock, now_ms};

static PENDING: Mutex<Vec<Ev>> = Mutex::new(Vec::new());
static WHY: LazyLock<Mutex<HashMap<String, String>>> = LazyLock::new(Mutex::default);

/// Something worth the panel's log: a retry, a wait, a failure.
pub fn event(model: &str, kind: EvKind, text: &str) {
    lock(&PENDING).push(Ev { at: now_ms(), model: model.into(), kind, text: text.into() });
}

/// Why `model` is about to be unloaded — said when the unload shows.
pub fn unload_why(model: &str, text: &str) {
    lock(&WHY).insert(model.into(), text.into());
}

/// Everything said since the last call.
pub fn drain() -> Vec<Ev> {
    std::mem::take(&mut *lock(&PENDING))
}

/// The reason given for `model`'s unload, once.
pub fn why_of(model: &str) -> Option<String> {
    lock(&WHY).remove(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn said_once() {
        event("m/said", EvKind::Retry, "again");
        assert!(drain().iter().any(|e| e.model == "m/said" && e.kind == EvKind::Retry && e.text == "again"));
        assert!(!drain().iter().any(|e| e.model == "m/said"));
        unload_why("m/why", "to make room");
        assert_eq!(why_of("m/why").as_deref(), Some("to make room"));
        assert_eq!(why_of("m/why"), None);
    }
}

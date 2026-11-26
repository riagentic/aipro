//! The user's app order, pause and solo, and an app's rank in it.

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct Policy {
    /// App ids, most important first; every app aipro has seen.
    pub order: Vec<String>,
    pub paused: Vec<String>,
    /// Only this app is served.
    pub solo: Option<String>,
}

pub const NO_POLICY: Policy = Policy { order: Vec::new(), paused: Vec::new(), solo: None };

/// Solo app first (-1), then the order; unknown apps last.
pub fn rank_of(p: &Policy, app: &str) -> i64 {
    if p.solo.as_deref() == Some(app) {
        return -1;
    }
    p.order.iter().position(|x| x == app).unwrap_or(p.order.len()) as i64
}

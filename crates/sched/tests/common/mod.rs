//! Test builders: the fields a rule reads, the rest empty.
#![allow(dead_code)]

use aipro_contract::{Lease, Req, Status};
use serde_json::json;

pub fn req(id: &str, app: &str, model: &str, status: Status, end: u64, at: u64) -> Req {
    Req {
        id: id.into(),
        app: app.into(),
        task: None,
        model: model.into(),
        status,
        pct: 0.0,
        phase: String::new(),
        note: String::new(),
        rate: 0.0,
        avg: 0.0,
        unit: String::new(),
        at,
        end,
        boost: None,
        ran: None,
        priority: None,
        step: None,
        steps: None,
        mode: None,
        mode_detail: None,
        prefill: None,
    }
}

pub fn lease(app: &str, model: &str, beat: u64) -> Lease {
    let served = json!({ "model": model, "name": model, "engine": "llama", "task": "text.chat", "why": "quality",
        "note": "", "tier": "normal", "paid": false, "loaded": true, "sizeB": 0, "params": "", "quant": "" });
    serde_json::from_value(json!({ "id": "l", "app": app, "need": {}, "task": "text.chat", "model": model,
        "served": served, "priority": "interactive", "at": 0, "beat": beat }))
    .expect("a lease")
}

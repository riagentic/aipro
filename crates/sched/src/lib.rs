//! aipro's pure scheduling, policy and protocol rules: no I/O, no clock — time comes in as `now`
//! (epoch ms). One module per TS file of the Deno aipro's `src/lib`.

pub mod engine;
pub mod linger;
pub mod load;
pub mod openai;
pub mod params;
pub mod plain;
pub mod priority;
pub mod rank;
pub mod remote;
pub mod same;
pub mod schedule;
pub mod tasks;
pub mod transcript;

use serde_json::Value;

/// JS `String(x ?? "")`: null / absent → "", a string as is, anything else as JSON text.
pub(crate) fn js_string(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(x) => x.to_string(),
    }
}

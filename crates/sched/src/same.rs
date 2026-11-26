//! Write only what changed.

use serde_json::{Map, Value};

/// The fields of `next` whose value differs from `prev`'s (by content; absent ≠ null). Over JSON
/// values: callers diff their state's serialized form, as TS diffs objects by `JSON.stringify`.
pub fn changed(prev: &Value, next: &Value) -> Map<String, Value> {
    let fields = next.as_object().into_iter().flatten();
    fields.filter(|(k, v)| prev.get(k.as_str()) != Some(v)).map(|(k, v)| (k.clone(), v.clone())).collect()
}

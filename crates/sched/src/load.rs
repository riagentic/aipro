//! Load per minute — how many requests ran at once, on average, in each of the last minutes (like a
//! CPU graph, with requests for cores).

use aipro_contract::Req;
use std::collections::BTreeMap;

pub const MINUTE_MS: u64 = 60_000;
/// Minutes of load kept and drawn.
pub const LOAD_MINUTES: u64 = 60;

/// Busy time per minute: minute number (epoch ms ÷ 1 min) → ms. JSON: `{"6": 30000}`.
pub type Load = BTreeMap<u64, u64>;

/// A request's run time added to `load`, split by minute.
pub fn add_busy(mut load: Load, r: &Req, now: u64) -> Load {
    let Some(ran) = r.ran else { return load }; // never ran: queued, refused, dropped
    let b = if r.end != 0 { r.end } else { now }.min(now);
    let mut t = ran;
    while t < b {
        let m = t / MINUTE_MS;
        let next = b.min((m + 1) * MINUTE_MS);
        *load.entry(m).or_default() += next - t;
        t = next;
    }
    load
}

/// `load` without the minutes too old to draw.
pub fn trim_load(mut load: Load, now: u64) -> Load {
    let from = (now / MINUTE_MS) as i64 - LOAD_MINUTES as i64;
    load.retain(|&m, _| m as i64 > from);
    load
}

/// One value per minute, oldest first, the last one the minute now: `kept` (finished requests no
/// longer listed) plus the listed ones. TS defaults: `kept` empty, `minutes` [`LOAD_MINUTES`].
pub fn load_per_minute(reqs: &[Req], now: u64, kept: Load, minutes: u64) -> Vec<f64> {
    let busy = reqs.iter().fold(kept, |l, r| add_busy(l, r, now));
    let last = (now / MINUTE_MS) as i64;
    (0..minutes as i64)
        .map(|i| {
            let m = last - minutes as i64 + 1 + i;
            // The minute now has run only partly: average over what has passed.
            let span = if m == last { (now as i64 - m * MINUTE_MS as i64).max(1) } else { MINUTE_MS as i64 };
            let ms = u64::try_from(m).ok().and_then(|m| busy.get(&m)).copied().unwrap_or(0);
            ms as f64 / span as f64
        })
        .collect()
}

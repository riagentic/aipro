//! The Overview's active requests: a fast request would only blink there, so a finished one stays
//! [`LINGER_MS`], then fades for [`FADE_MS`] — unless its app sends a newer one, which takes its
//! place.

use aipro_contract::{LIVE, Req};

pub const LINGER_MS: u64 = 3_000;
pub const FADE_MS: u64 = 1_000;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shown<'a> {
    pub r: &'a Req,
    pub fading: bool,
}

pub fn lingering(reqs: &[Req], now: u64) -> Vec<Shown<'_>> {
    let newer = |r: &Req| reqs.iter().any(|x| x.app == r.app && x.id != r.id && x.at > r.at);
    reqs.iter()
        .filter_map(|r| {
            if LIVE.contains(&r.status) {
                return Some(Shown { r, fading: false });
            }
            let gone = now.saturating_sub(if r.end != 0 { r.end } else { r.at });
            (gone < LINGER_MS + FADE_MS && !newer(r)).then_some(Shown { r, fading: gone >= LINGER_MS })
        })
        .collect()
}

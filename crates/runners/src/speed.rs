//! Speed of a running request: current (last window) and average. The
//! caller supplies the clock (ms).

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::js_round;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Speed {
    pub rate: f64,
    pub avg: f64,
}

#[derive(Debug, Clone)]
pub struct Speedo {
    window_ms: u64,
    /// (time, units)
    ticks: VecDeque<(u64, u64)>,
    first: u64,
    total: u64,
}

impl Default for Speedo {
    fn default() -> Self {
        Self::new(1_500)
    }
}

fn round(n: f64) -> f64 {
    if n >= 100.0 { js_round(n) } else { js_round(n * 10.0) / 10.0 }
}

impl Speedo {
    pub fn new(window_ms: u64) -> Self {
        Self { window_ms, ticks: VecDeque::new(), first: 0, total: 0 }
    }

    /// `n` units (tokens, steps…) done at time `t`.
    pub fn add(&mut self, t: u64, n: u64) {
        if self.first == 0 {
            self.first = t;
        }
        self.total += n;
        self.ticks.push_back((t, n));
        while self.ticks.front().is_some_and(|&(at, _)| at.saturating_add(self.window_ms) < t) {
            self.ticks.pop_front();
        }
    }

    /// Correct the total with the runtime's own count (usage.completion_tokens).
    pub fn set_total(&mut self, n: u64) {
        if n > 0 {
            self.total = n;
        }
    }

    pub fn total(&self) -> u64 {
        self.total
    }

    pub fn read(&self, now: u64) -> Speed {
        let recent: u64 =
            self.ticks.iter().filter(|&&(t, _)| t.saturating_add(self.window_ms) >= now).map(|t| t.1).sum();
        let span = now as f64 - self.first as f64;
        let window = self.window_ms as f64;
        Speed {
            rate: if self.ticks.is_empty() {
                0.0
            } else {
                round(recent as f64 / (window.min(if span != 0.0 { span } else { window }) / 1000.0))
            },
            avg: if span > 0.0 { round(self.total as f64 / (span / 1000.0)) } else { 0.0 },
        }
    }
}

/// Split an SSE byte stream's text into complete `data:` payloads, and the
/// unfinished rest.
pub fn sse_lines(buf: &str) -> (Vec<&str>, &str) {
    let mut parts: Vec<&str> = buf.split('\n').collect();
    let rest = parts.pop().unwrap_or_default();
    let events = parts.into_iter().map(str::trim).filter_map(|l| l.strip_prefix("data:")).map(str::trim).collect();
    (events, rest)
}

#[cfg(test)]
mod tests {
    use super::*;

    // engine.test.ts
    #[test]
    fn current_window_and_average() {
        let mut s = Speedo::new(1_000);
        for t in (1_000..=3_000).step_by(100) {
            s.add(t, 1); // 10/s
        }
        let Speed { rate, avg } = s.read(3_000);
        assert_eq!([rate.round(), avg.round()], [11.0, 11.0]);
        s.set_total(40);
        assert_eq!(s.total(), 40);
    }

    #[test]
    fn rounding_and_empty() {
        let mut s = Speedo::default();
        assert_eq!(s.read(5), Speed { rate: 0.0, avg: 0.0 });
        s.add(1_000, 3);
        // span 0: the rate is over the whole window, the average unknown
        assert_eq!(s.read(1_000), Speed { rate: 2.0, avg: 0.0 });
        s.add(1_500, 300);
        assert_eq!(s.read(1_500).avg, 606.0); // ≥ 100: whole numbers
        s.set_total(0); // ignored
        assert_eq!(s.total(), 303);
    }

    #[test]
    fn sse_lines_complete_data_payloads_and_the_rest() {
        let (events, rest) = sse_lines("data: {\"a\":1}\n\n: ping\n data:[DONE] \ndata: par");
        assert_eq!(events, [r#"{"a":1}"#, "[DONE]"]);
        assert_eq!(rest, "data: par");
        assert_eq!(sse_lines("data: x"), (vec![], "data: x"));
    }
}

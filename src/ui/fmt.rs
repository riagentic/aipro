//! Display helpers (aio's `src/ui/fmt.ts`), pure. Numbers are written as
//! JavaScript wrote them (`toFixed`, `Math.round`), so the panel reads the same.
use aipro_contract::Task;
use aipro_pick::taskdef::task_name;
use aipro_runners::hw::Gpu;

/// JavaScript's `Math.round`: halves toward +∞.
pub fn round(x: f64) -> f64 {
    let f = x.floor();
    if x - f >= 0.5 { f + 1.0 } else { f }
}

/// JavaScript's `x.toFixed(d)`: an exact half rounds away from zero.
pub fn fixed(x: f64, d: usize) -> String {
    let exact = format!("{:.*}", d + 30, x.abs());
    let cut = exact.len() - 30;
    let up = exact.as_bytes()[cut] >= b'5';
    let mut digits: Vec<u8> = exact[..cut].bytes().filter(|b| *b != b'.').collect();
    if up {
        let mut i = digits.len();
        loop {
            if i == 0 {
                digits.insert(0, b'1');
                break;
            }
            i -= 1;
            if digits[i] == b'9' {
                digits[i] = b'0';
            } else {
                digits[i] += 1;
                break;
            }
        }
    }
    let s = String::from_utf8(digits).unwrap_or_default();
    let (int, frac) = s.split_at(s.len() - d);
    let sign = if x < 0.0 && s.bytes().any(|b| b != b'0') { "-" } else { "" };
    if d == 0 { format!("{sign}{int}") } else { format!("{sign}{int}.{frac}") }
}

/// "1.5 GB", "800 MB", "—" for nothing.
pub fn gb(b: u64) -> String {
    let x = b as f64;
    if b == 0 {
        "—".into()
    } else if x >= 1e9 {
        format!("{} GB", fixed(x / 1e9, if x >= 1e10 { 0 } else { 1 }))
    } else {
        format!("{} MB", round(x / 1e6))
    }
}

/// `part` of `whole` in whole percent, at most 100.
pub fn pct(part: u64, whole: u64) -> u64 {
    if whole == 0 { 0 } else { round(part as f64 / whole as f64 * 100.0).min(100.0) as u64 }
}

/// The same for a measured value (a load, in %).
pub fn pct_f(part: f64, whole: f64) -> u64 {
    if whole <= 0.0 { 0 } else { round(part / whole * 100.0).clamp(0.0, 100.0) as u64 }
}

/// "now", "12s ago", "3m ago", "2h ago", "4d ago".
pub fn ago(at: u64, now: u64) -> String {
    let s = round((now as f64 - at as f64) / 1000.0).max(0.0) as u64;
    match s {
        0..5 => "now".into(),
        5..60 => format!("{s}s ago"),
        60..3600 => format!("{}m ago", s / 60),
        3600..86400 => format!("{}h ago", s / 3600),
        _ => format!("{}d ago", s / 86400),
    }
}

/// "800 ms", "4.2 s", "3m 12s".
pub fn dur(ms: u64) -> String {
    if ms < 1000 {
        format!("{ms} ms")
    } else if ms < 60_000 {
        format!("{} s", fixed(ms as f64 / 1000.0, 1))
    } else {
        let s = round(ms as f64 / 1000.0) as u64;
        format!("{}m {}s", s / 60, s % 60)
    }
}

/// A long span, for limits: "24 h", "1.5 h", "90 min".
pub fn span(ms: u64) -> String {
    if ms >= 3_600_000 {
        let h: f64 = fixed(ms as f64 / 3_600_000.0, 1).parse().unwrap_or_default();
        format!("{h} h")
    } else {
        format!("{} min", round(ms as f64 / 60_000.0))
    }
}

/// "Text · Translate", or "—" for none.
pub fn task_label(t: Option<Task>) -> String {
    t.map_or_else(|| "—".into(), task_name)
}

/// A GPU's name; 🖥️ = a monitor is connected (models load on another card first, and aipro
/// keeps this one's reserve free).
pub fn gpu_name(g: &Gpu) -> String {
    if g.display { format!("{} 🖥️", g.name) } else { g.name.clone() }
}

/// "3/14/2026": the day of `ms` (UTC), as an en page's `toLocaleDateString` writes it.
pub fn day(ms: u64) -> String {
    // Howard Hinnant's civil_from_days.
    let z = (ms / 86_400_000) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    format!("{m}/{d}/{}", yoe + era * 400 + i64::from(m <= 2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_read_as_the_ts_panel_wrote_them() {
        assert_eq!(
            (gb(0), gb(300_000_000), gb(1_500_000_000), gb(24_000_000_000)),
            ("—".into(), "300 MB".into(), "1.5 GB".into(), "24 GB".into())
        );
        assert_eq!((fixed(1.25, 1), fixed(0.05, 1), fixed(2.0, 1)), ("1.3".into(), "0.1".into(), "2.0".into()));
        assert_eq!((pct(2, 24), pct(30, 24), pct(1, 0)), (8, 100, 0));
        assert_eq!((dur(800), dur(4_250), dur(192_400)), ("800 ms".into(), "4.3 s".into(), "3m 12s".into()));
        assert_eq!(
            (span(86_400_000), span(5_400_000), span(1_800_000)),
            ("24 h".into(), "1.5 h".into(), "30 min".into())
        );
        assert_eq!(
            (ago(0, 3_000), ago(0, 30_000), ago(0, 7_200_000), ago(5, 0)),
            ("now".into(), "30s ago".into(), "2h ago".into(), "now".into())
        );
        assert_eq!((day(0), day(1_773_446_400_000)), ("1/1/1970".into(), "3/14/2026".into()));
    }
}

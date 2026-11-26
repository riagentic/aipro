//! aipro's model rules: runtimes' model lists → [`models::Model`], what each task means, the defaults,
//! need → model, what `models()` lists, Hugging Face specs, pipelines, the model log and the busy icon.
//! Pure: time, hardware and pool state come in as arguments. One module per TS file of `src/lib`
//! (and the pure part of `src/cell/ctx.ts`).

pub mod acquire;
pub mod ctx;
pub mod defaults;
pub mod events;
pub mod glow;
pub mod listing;
pub mod models;
pub mod pick;
pub mod pipeline;
pub mod taskdef;

/// JavaScript's `Math.round`: halves toward +∞.
pub(crate) fn js_round(x: f64) -> f64 {
    let f = x.floor();
    if x - f >= 0.5 { f + 1.0 } else { f }
}

/// JavaScript's `x.toFixed(d)`: an exact half rounds away from zero (Rust's `{:.d}` rounds it to even).
pub(crate) fn to_fixed(x: f64, d: usize) -> String {
    // The exact decimal expansion, far enough to see past the rounding digit.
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
    let int = digits.len() - d;
    let mut s = String::from_utf8(digits[..int].to_vec()).unwrap_or_default();
    if d > 0 {
        s.push('.');
        s.push_str(std::str::from_utf8(&digits[int..]).unwrap_or_default());
    }
    if x < 0.0 { format!("-{s}") } else { s }
}

/// `x / 2^30` to one decimal, as the refusals write memory: "34.5 GB".
pub(crate) fn gb(b: f64) -> String {
    format!("{} GB", to_fixed(b / aipro_runners::hw::GB as f64, 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn to_fixed_rounds_as_js() {
        assert_eq!(to_fixed(0.25, 1), "0.3");
        assert_eq!(to_fixed(2.5, 0), "3");
        assert_eq!(to_fixed(0.35, 1), "0.3"); // 0.34999… in binary
        assert_eq!(to_fixed(9.96, 1), "10.0");
        assert_eq!(to_fixed(12.0, 0), "12");
        assert_eq!(to_fixed(-1.25, 1), "-1.3");
        assert_eq!(to_fixed(-0.01, 1), "-0.0");
    }
}

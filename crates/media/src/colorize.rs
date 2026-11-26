//! bw2col's colorize CLI as aipro reads it: its stage lines and progress bars → one overall fraction. Pure.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;

/// In run order: a later stage compares greater.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ColorizeStage {
    Probe,
    Extract,
    Scenes,
    Colorize,
    Propagate,
    Assemble,
    Done,
}

use ColorizeStage::*;

/// The stages in run order, each with its share of a run (measured: colour and propagation are ~90% of a
/// clip's time; the rest is ffmpeg).
const SHARE: &[(ColorizeStage, f64)] = &[
    (Probe, 0.0),
    (Extract, 0.04),
    (Scenes, 0.01),
    (Colorize, 0.43),
    (Propagate, 0.47),
    (Assemble, 0.05),
    (Done, 0.0),
];

fn share(s: ColorizeStage) -> f64 {
    SHARE.iter().find(|x| x.0 == s).map_or(0.0, |x| x.1)
}

/// The share of every stage before `s`.
fn before(s: ColorizeStage) -> f64 {
    SHARE.iter().take_while(|x| x.0 != s).fold(0.0, |a, x| a + x.1)
}

static BAR: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(Colorize|Stabilize)\s+\[[^\]]*\]\s+[0-9]+%\s*\|\s*([0-9]+)/([0-9]+)(?:\s*\|\s*ETA:\s*(\S+))?")
        .unwrap()
});

static LINES: LazyLock<Vec<(Regex, ColorizeStage, &str)>> = LazyLock::new(|| {
    [
        ("^Probing video", Probe, "reading the video"),
        ("^Extracting frames", Extract, "extracting frames"),
        ("^Detecting scenes", Scenes, "finding scenes"),
        ("^Colorizing", Colorize, "loading the colour model"),
        ("^Stabilizing colou?r", Propagate, "loading the propagation model"),
        ("^Assembling output", Assemble, "assembling the video"),
        ("^Done!", Done, "done"),
    ]
    .into_iter()
    .map(|(re, s, note)| (Regex::new(re).unwrap(), s, note))
    .collect()
});

#[derive(Clone, Debug, PartialEq)]
pub struct ColorizeStep {
    pub stage: ColorizeStage,
    /// 0..1 over the whole run.
    pub pct: f64,
    pub note: String,
}

/// One CLI line → where the run is, or `None` (a line that says nothing).
pub fn colorize_step(line: &str) -> Option<ColorizeStep> {
    if let Some(bar) = BAR.captures(line.trim()) {
        let s = if &bar[1] == "Colorize" { Colorize } else { Propagate };
        let done: f64 = bar[2].parse().unwrap_or(f64::NAN);
        let total = bar[3].parse::<f64>().ok().filter(|&t| t != 0.0).unwrap_or(1.0);
        let verb = if s == Colorize { "colouring" } else { "carrying colour" };
        return Some(ColorizeStep {
            stage: s,
            pct: before(s) + share(s) * (done / total).min(1.0),
            note: format!("{verb} {done}/{total}"),
        });
    }
    LINES.iter().find(|(re, ..)| re.is_match(line)).map(|&(_, s, note)| ColorizeStep {
        stage: s,
        pct: if s == Done { 1.0 } else { before(s) },
        note: note.into(),
    })
}

static PROBE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"@\s*[0-9.]+fps,\s*([0-9.]+)s").unwrap());

/// "  1920x1080 @ 25.00fps, 5.0s, ~126 frames" → 5 (the clip's seconds); NaN for a malformed number, as JS.
pub fn probe_secs(line: &str) -> Option<f64> {
    PROBE.captures(line).map(|m| m[1].parse().unwrap_or(f64::NAN))
}

const DDCOLOR: &[&str] = &["artistic", "large", "modelscope", "tiny"];
const QUALITY: &[&str] = &["draft", "normal", "best"];

/// JS `String(v)`.
fn js_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(a) => {
            a.iter().map(|x| if x.is_null() { String::new() } else { js_string(x) }).collect::<Vec<_>>().join(",")
        }
        Value::Object(_) => "[object Object]".into(),
        _ => v.to_string(),
    }
}

/// JS `Number(v)`.
fn js_number(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().unwrap_or(f64::NAN),
        Value::Bool(b) => f64::from(u8::from(*b)),
        Value::Null => 0.0,
        Value::Object(_) => f64::NAN,
        _ => {
            let s = js_string(v);
            let s = s.trim();
            let radix = |p: &str, r: u32| {
                let d = s.get(..2).filter(|x| x.eq_ignore_ascii_case(p)).map(|_| &s[2..])?;
                let d = d.strip_prefix('+').map_or(d, |_| "!"); // JS takes no sign here
                Some(u64::from_str_radix(d, r).map_or(f64::NAN, |n| n as f64))
            };
            if s.is_empty() {
                0.0
            } else if let Some(n) = radix("0x", 16).or_else(|| radix("0o", 8)).or_else(|| radix("0b", 2)) {
                n
            } else {
                s.parse().unwrap_or(f64::NAN)
            }
        }
    }
}

/// What is wrong with a colorize request's param values, or `None`.
pub fn bad_colorize(p: &BTreeMap<String, Value>) -> Option<String> {
    let off = |key: &str, ok: &[&str]| p.get(key).is_some_and(|v| !ok.contains(&js_string(v).as_str()));
    if off("ddcolor_model", DDCOLOR) {
        return Some(format!("ddcolor_model: one of {}", DDCOLOR.join(", ")));
    }
    if off("quality", QUALITY) {
        return Some(format!("quality: one of {}", QUALITY.join(", ")));
    }
    if p.get("input_size").is_some_and(|v| ![512.0, 1024.0].contains(&js_number(v))) {
        return Some("input_size: 512 or 1024".into());
    }
    None
}

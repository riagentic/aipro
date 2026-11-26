//! whisper-server's verbose_json → aipro's transcript: segments, each with its words timed (captions
//! need a time per word) and how sure whisper was of each (an app picks between languages by it).

use aipro_contract::{Segment, Word};
use regex::Regex;
use serde::Deserialize;
use std::sync::LazyLock;

/// To the ms (seconds, 3 decimals).
fn ms(s: f64) -> f64 {
    (s * 1000.0).round() / 1000.0
}

/// A confidence to 3 decimals; unknown = sure.
fn pr(p: Option<f64>) -> f64 {
    (p.unwrap_or(1.0) * 1000.0).round() / 1000.0
}

/// One segment of whisper's verbose_json (other fields ignored).
#[derive(Deserialize, Clone, Debug, PartialEq)]
pub struct RawSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    #[serde(default)]
    pub words: Vec<RawWord>,
}

/// One of whisper's pieces: a word, part of one, or punctuation.
#[derive(Deserialize, Clone, Debug, PartialEq)]
pub struct RawWord {
    pub word: String,
    pub start: f64,
    pub end: f64,
    pub probability: Option<f64>,
}

static SPECIAL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\s*\[_?[A-Z_]+_?\]|^<\|").expect("a valid pattern"));

/// whisper's pieces → whole words: a piece with no leading space (a comma, the rest of a word)
/// joins the word before it, which keeps its least sure piece's confidence; special tokens drop.
pub fn join_words(pieces: &[RawWord]) -> Vec<Word> {
    let mut out: Vec<Word> = Vec::new();
    for p in pieces {
        if SPECIAL.is_match(&p.word) || p.word.trim().is_empty() {
            continue;
        }
        match out.last_mut() {
            Some(last) if !p.word.starts_with(char::is_whitespace) => {
                last.word.push_str(&p.word);
                last.end = ms(p.end);
                last.p = last.p.min(pr(p.probability));
            }
            _ => {
                out.push(Word { word: p.word.trim().into(), start: ms(p.start), end: ms(p.end), p: pr(p.probability) })
            }
        }
    }
    out
}

pub fn segments_of(raw: &[RawSegment]) -> Vec<Segment> {
    raw.iter()
        .map(|x| Segment { start: x.start, end: x.end, text: x.text.trim().into(), words: join_words(&x.words) })
        .collect()
}

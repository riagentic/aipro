//! What a media model actually renders for a request: the size it draws well, and a long clip as passes
//! it can make (the app asks for a size and a length; aipro knows each model's limits). Pure.

use aipro_contract::ModelSpec;
use aipro_contract::js::num;
use serde::{Deserialize, Serialize};

use crate::media_catalog::renders_whole;

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    pub width: u64,
    pub height: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Landscape,
    Portrait,
    Square,
}

/// `v` on the grid, at least one cell (all values here are positive, so `round` is JS's).
fn snap(v: f64, multiple: u64) -> u64 {
    let m = multiple as f64;
    m.max((v / m).round() * m) as u64
}

/// The largest frame a model renders natively in this shape (16:9, 9:16 or square): its whole pixel
/// budget, snapped DOWN to its grid.
pub fn model_size(m: &ModelSpec, shape: Shape) -> Size {
    let ratio = if shape == Shape::Square { 1.0 } else { 16.0 / 9.0 };
    let mult = m.size_multiple as f64;
    let down = |v: f64| mult.max((v / mult).floor() * mult) as u64;
    let h = (m.max_pixels as f64 / ratio).sqrt();
    let (long, short) = (down(h * ratio), down(h));
    if shape == Shape::Portrait { Size { width: short, height: long } } else { Size { width: long, height: short } }
}

/// What the model generates for an asked size: shrunk to its pixel budget (or raised to its floor),
/// aspect kept, snapped to its grid. `.1` (upscale): the app asked for more than the model draws —
/// enlarge on the way out.
pub fn native_size(asked: Size, m: &ModelSpec) -> (Size, bool) {
    let (w, h) = (asked.width as f64, asked.height as f64);
    let pixels = w * h;
    let (max, floor) = (m.max_pixels as f64, m.min_pixels.unwrap_or(0) as f64);
    let scale = if pixels > max {
        (max / pixels).sqrt()
    } else if pixels < floor {
        (floor / pixels).sqrt()
    } else {
        1.0
    };
    let size = Size { width: snap(w * scale, m.size_multiple), height: snap(h * scale, m.size_multiple) };
    (size, size.width < asked.width || size.height < asked.height)
}

pub const MAX_SECONDS: f64 = 300.0;

/// A clip as passes: video models emit `k·frameMultiple + 1` frames and cap well below a long clip, so it
/// is made in segments, each starting from the last frame of the one before (not repeated).
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct FramePlan {
    pub fps: u64,
    /// Delivered, the overlaps dropped.
    pub frames: u64,
    pub segments: u64,
    pub frames_per_segment: u64,
    #[serde(serialize_with = "num")]
    pub seconds: f64,
}

pub fn frame_plan(seconds: f64, m: &ModelSpec) -> FramePlan {
    let fps = m.fps.unwrap_or(24);
    let mult = m.frame_multiple.unwrap_or(8);
    let secs = MAX_SECONDS.min(seconds.max(0.1));
    let wanted = (mult + 1).max((secs * fps as f64).round() as u64);
    let grid = |n: u64| (n - 1).div_ceil(mult) * mult + 1;
    // the cap snapped DOWN onto the grid: a pass never exceeds it
    let cap = (mult + 1).max(m.max_frames.unwrap_or(121).saturating_sub(1) / mult * mult + 1);
    let total = grid(wanted);
    let round = |f: u64| (f as f64 / fps as f64 * 100.0).round() / 100.0;
    if renders_whole(m) {
        // its soundtrack cannot be cut at a seam
        return FramePlan { fps, frames: total, segments: 1, frames_per_segment: total, seconds: round(total) };
    }
    let segments = (total - 1).div_ceil(cap - 1);
    // balanced, not filled to the cap: the shortest grid length covering it
    let per = grid((total - 1).div_ceil(segments) + 1);
    let frames = 1 + segments * (per - 1);
    FramePlan { fps, frames, segments, frames_per_segment: per, seconds: round(frames) }
}

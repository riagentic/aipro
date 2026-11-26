//! The window and tray icon: while aipro works a light runs round the icon's edge (frames:
//! assets/busy); the tray tooltip always says what runs, what waits and which models are in memory.
//! Pure: what to send, given what was sent.

use std::sync::LazyLock;

use aipro_contract::{Req, Status};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::events::mode_label;
use crate::models::{Model, Phase};

pub const FRAMES: [&str; 16] = [
    "/assets/busy/00.png",
    "/assets/busy/01.png",
    "/assets/busy/02.png",
    "/assets/busy/03.png",
    "/assets/busy/04.png",
    "/assets/busy/05.png",
    "/assets/busy/06.png",
    "/assets/busy/07.png",
    "/assets/busy/08.png",
    "/assets/busy/09.png",
    "/assets/busy/10.png",
    "/assets/busy/11.png",
    "/assets/busy/12.png",
    "/assets/busy/13.png",
    "/assets/busy/14.png",
    "/assets/busy/15.png",
];
pub const FPS: u8 = 10;
/// Windows shows this much of a tooltip (aio refuses longer), in UTF-16 units.
const TIP_MAX: usize = 127;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Glow {
    pub on: bool,
    pub tip: String,
}

/// An icon change, field for field aio's `Tell::Icon`: frames `Some([])` = the app's own icon again,
/// `None` = as it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IconChange {
    pub window: Option<Vec<String>>,
    pub tray: Option<Vec<String>>,
    pub tooltip: Option<String>,
    /// 0 when no frames change.
    pub fps: u8,
}

static QUANT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new("(?i)[-_.](UD-)?(I?Q[0-9][0-9A-Za-z_]*|F16|BF16|F32)$").expect("a valid pattern"));

/// "Qwen3.8-27B-UD-Q4_K_XL" → "Qwen3.8-27B": the quant says nothing here.
pub fn short_name(name: &str) -> String {
    QUANT.replace(name, "").into_owned()
}

/// "Qwen3.8-27B · HYBRID", "Hy-MT2 · loading".
fn model_line(m: &Model) -> String {
    let state = match m.phase {
        Some(Phase::Loading) => "loading",
        Some(Phase::Unloading) => "unloading",
        None => m.mode.map_or("loaded", mode_label),
    };
    format!("{} · {state}", short_name(&m.name))
}

fn utf16_len(s: &str) -> usize {
    s.encode_utf16().count()
}

pub fn glow_of(reqs: &[Req], models: &[Model]) -> Glow {
    // Waiting for GPU room is not work yet: such a request goes back to the queue when there is none,
    // and would only blink the icon.
    let room = |r: &Req| r.status == Status::Active && r.note == "making room";
    let running = reqs.iter().filter(|r| r.status == Status::Active && !room(r)).count();
    let queued = reqs.iter().filter(|r| r.status == Status::Queued || room(r)).count();
    let head = if running > 0 || queued > 0 {
        format!("aipro — {running} running · {queued} queued")
    } else {
        "aipro — idle".into()
    };
    let lines: Vec<String> = models.iter().filter(|m| m.loaded || m.phase.is_some()).map(model_line).collect();
    // Every model that fits; the rest counted.
    let mut tip = head;
    for (i, l) in lines.iter().enumerate() {
        let more = lines.len() - i - 1;
        let next = format!("{tip}\n{l}");
        let tail = if more > 0 { format!("\n+{more} more") } else { String::new() };
        if utf16_len(&next) + utf16_len(&tail) > TIP_MAX {
            tip += &format!("\n+{} more", lines.len() - i);
            break;
        }
        tip = next;
    }
    Glow { on: running > 0, tip }
}

/// The icon change from `prev` to `next`, or None when nothing changes. Turning on or off swaps the
/// frames; otherwise only the tooltip moves (a new frame list would restart the animation).
pub fn glow_change(prev: Option<&Glow>, next: &Glow) -> Option<IconChange> {
    match prev {
        Some(p) if p.on == next.on => (p.tip != next.tip).then(|| IconChange {
            window: None,
            tray: None,
            tooltip: Some(next.tip.clone()),
            fps: 0,
        }),
        _ => {
            let frames: Vec<String> = if next.on { FRAMES.map(String::from).to_vec() } else { vec![] };
            Some(IconChange {
                window: Some(frames.clone()),
                tray: Some(frames),
                tooltip: Some(next.tip.clone()),
                fps: FPS,
            })
        }
    }
}

//! The busy icon: while aipro works a light runs round the window's and the tray's icon, and the
//! tray's tooltip says what runs, what waits and which models are in memory. It follows the
//! broker from the app's process, window shown or not. On as a request starts; off only at the
//! 5 s look, so back-to-back requests keep one animation running instead of blinking.
use std::sync::{Arc, Mutex};
use std::time::Duration;

use aio::Handle;
use aio_shell::desktop::{self, Icon};
use aipro_contract::LIVE;
use aipro_pick::glow::{Glow, IconChange, glow_change, glow_of};

use crate::broker::Broker;

/// The busy icon's frames (assets/busy): a light running round the icon's edge.
const BUSY: [&[u8]; 16] = [
    include_bytes!("../assets/busy/00.png"),
    include_bytes!("../assets/busy/01.png"),
    include_bytes!("../assets/busy/02.png"),
    include_bytes!("../assets/busy/03.png"),
    include_bytes!("../assets/busy/04.png"),
    include_bytes!("../assets/busy/05.png"),
    include_bytes!("../assets/busy/06.png"),
    include_bytes!("../assets/busy/07.png"),
    include_bytes!("../assets/busy/08.png"),
    include_bytes!("../assets/busy/09.png"),
    include_bytes!("../assets/busy/10.png"),
    include_bytes!("../assets/busy/11.png"),
    include_bytes!("../assets/busy/12.png"),
    include_bytes!("../assets/busy/13.png"),
    include_bytes!("../assets/busy/14.png"),
    include_bytes!("../assets/busy/15.png"),
];

/// Show an icon change: the frames on or off (`Some(vec![])`: the app's own icon), the tooltip.
fn show(c: &IconChange) {
    let frames: &[&[u8]] = if c.window.as_ref().is_some_and(|f| !f.is_empty()) { &BUSY } else { &[] };
    for (which, asked) in [(Icon::Window, &c.window), (Icon::Tray, &c.tray)] {
        if asked.is_some()
            && let Err(e) = desktop::icon(which, frames, c.fps)
        {
            aio::warn!("busy icon: {e}");
        }
    }
    if let Some(tip) = &c.tooltip {
        desktop::tooltip(tip);
    }
}

/// What the icon shows now.
#[derive(Default)]
pub struct Busy(Mutex<Option<Glow>>);

impl Busy {
    /// The icon for `b`; turned off only when `may_stop`.
    pub fn look(&self, b: &Broker, may_stop: bool) {
        let live: Vec<_> = b.reqs.iter().filter(|r| LIVE.contains(&r.status)).cloned().collect();
        let next = glow_of(&live, &b.pool.models);
        if !next.on && !may_stop {
            return;
        }
        let mut shown = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = glow_change(shown.as_ref(), &next) {
            show(&c);
        }
        *shown = Some(next);
    }
}

/// Follow `broker`: each change may turn the icon on; every 5 s it may go off.
pub fn follow(broker: &Handle<Broker>) {
    let busy = Arc::new(Busy::default());
    let b = busy.clone();
    broker.listen(move |s| b.look(s, false));
    let h = broker.clone();
    aio::rt().spawn(async move {
        loop {
            busy.look(&h.state(), true);
            tokio::time::sleep(Duration::from_secs(5)).await;
        }
    });
}

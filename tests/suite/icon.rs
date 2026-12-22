//! The busy icon (the icon's state is the process's: nothing else here changes it).
//! While a request runs, the icon's gear turns on the window's and the tray's;
//! the tray's tooltip says what runs, what waits and what is in memory. It
//! follows the broker (window shown or not); off only at the 5 s look.
use std::sync::Arc;

use aio_shell::desktop::{Showing, icon_state};
use aipro::broker::{Broker, PoolFacts};
use aipro::busy::Busy;
use aipro_contract::{Req, Status};
use aipro_pick::models::{Model, RuntimeId};
fn running(id: &str, model: &str) -> Req {
    Req {
        id: id.into(),
        app: "app-a".into(),
        task: None,
        model: model.into(),
        status: Status::Active,
        pct: -1.0,
        phase: String::new(),
        note: String::new(),
        rate: 0.0,
        avg: 0.0,
        unit: String::new(),
        at: 1,
        end: 0,
        boost: None,
        ran: None,
        priority: None,
        step: None,
        steps: None,
        mode: None,
        mode_detail: None,
        prefill: None,
    }
}

#[test]
fn a_running_request_lights_the_icons_until_the_5s_look_finds_it_idle() {
    let mut m = Model::new("mid:8b", RuntimeId::Ollama, true);
    m.loaded = true;
    let pool = PoolFacts { models: Arc::new(vec![m]), ..PoolFacts::default() };
    let busy = Busy::default();
    let working = Broker { reqs: vec![running("a1", "ollama/mid:8b")], pool: pool.clone(), ..Broker::default() };
    busy.look(&working, false);
    let on = Showing::Animated { frames: 8, fps: 10 };
    let now = icon_state();
    assert_eq!((now.window, now.tray), (on, on));
    assert_eq!(now.tooltip.as_deref(), Some("aipro — 1 running · 0 queued\nmid:8b · loaded"));

    let idle = Broker { pool, ..Broker::default() };
    busy.look(&idle, false);
    assert_eq!(icon_state().window, on, "back-to-back requests keep one animation");
    busy.look(&idle, true);
    let now = icon_state();
    assert_eq!((now.window, now.tray), (Showing::Own, Showing::Own), "the app's own icon again");
    assert_eq!(now.tooltip.as_deref(), Some("aipro — idle\nmid:8b · loaded"));
}

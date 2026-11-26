//! The busy icon (its own test binary: the icon's state is the process's).
//! While a request runs, a light runs round the window's and the tray's icon;
//! the tray's tooltip says what runs, what waits and what is in memory.
use aio::serde_json::to_value;
use aio::testing::{Mount, seeded_source};
use aio_shell::desktop::{Showing, icon_state};
use aipro::broker::Broker;
use aipro::pool::Pool;
use aipro::ui::cells::{broker, pool};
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
    }
}

#[test]
fn a_running_request_lights_the_icons_and_the_tooltip_says_what_runs() {
    let mut m = Model::new("mid:8b", RuntimeId::Ollama, true);
    m.loaded = true;
    let p = to_value(Pool { models: vec![m], ..Pool::default() }).unwrap();
    let b = to_value(Broker { reqs: vec![running("a1", "ollama/mid:8b")], ..Broker::default() }).unwrap();
    let mut ui = Mount::default()
        .before(move || {
            *pool::HANDLE.write() = seeded_source(p.clone());
            *broker::HANDLE.write() = seeded_source(b.clone());
        })
        .app(aipro::App);
    let busy = Showing::Animated { frames: 16, fps: 10 };
    let now = icon_state();
    assert_eq!((now.window, now.tray), (busy, busy));
    assert_eq!(now.tooltip.as_deref(), Some("aipro — 1 running · 0 queued\nmid:8b · loaded"));

    let idle = to_value(Broker::default()).unwrap();
    ui.run(move || *broker::HANDLE.write() = seeded_source(idle.clone()));
    let now = icon_state();
    assert_eq!((now.window, now.tray), (Showing::Own, Showing::Own), "the app's own icon again");
    assert_eq!(now.tooltip.as_deref(), Some("aipro — idle\nmid:8b · loaded"));
}

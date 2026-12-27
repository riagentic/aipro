// The launcher: the app is the library, so `ax dev` can hot-patch all of it.
// A release build on Windows is a window app: no console opens with it.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]
use aio_shell::Start;
use aio_shell::desktop::{Item, Tray};
use app::ui::cells::{broker, pool, remote};

/// The tray's menu (the runtime adds Show, Hide and Quit after it).
static TRAY: [Item; 4] =
    [Item::go("Overview", "/"), Item::go("Requests", "/requests"), Item::go("Tasks", "/tasks"), Item::SEPARATOR];

const USAGE: &str = "## Command line

usage: aipro [--help] [--licences] [--update-runtimes]

  --licences           the licences of aipro and of the software in it
  --update-runtimes    newest llama.cpp, Basalt and Strata, then exit

environment:
  AIPRO_HOME          data and models (default ~/.aipro)
  AIPRO_OPENAI_PORT   OpenAI-compatible API on 127.0.0.1 (default 7844)
  AIPRO_DOOR_PORT     door for other machines, off until turned on (default 7843)
  AIPRO_STRATA_ROOT   a Strata build to run
  AIPRO_BASALT_ROOT   a Basalt build to run
  AIPRO_FITQ_BIN      a tensorfold-native to run
  AIPRO_MUSIC_ROOT    an ACE-Step install for music
  AIPRO_COLORIZE_ROOT a colorizer checkout
";

/// Print `text`; a reader that stops early (`| head`) is no error.
fn show(text: &str) -> std::io::Result<()> {
    match std::io::Write::write_all(&mut std::io::stdout(), text.as_bytes()) {
        Err(e) if e.kind() != std::io::ErrorKind::BrokenPipe => Err(e),
        _ => Ok(()),
    }
}

fn main() -> std::io::Result<()> {
    // Everything a client app needs, before anything starts (no window, no runtime, no lock).
    if std::env::args().skip(1).any(|a| a == "--help" || a == "-h") {
        return show(&format!("{}\n{USAGE}", include_str!("../../docs/client.md")));
    }
    if std::env::args().skip(1).any(|a| a == "--licences" || a == "--licenses") {
        return show(include_str!("../../assets/licences.txt"));
    }
    // The newest engines, without rebuilding aipro.
    if std::env::args().any(|a| a == "--update-runtimes") {
        let ok = app::boot::update_runtimes()?;
        println!("A running aipro takes them after a restart.");
        std::process::exit(i32::from(!ok));
    }
    // The door to other machines, started by aipro (app::door): its own app, no window.
    if std::env::args().any(|a| a == "--door") {
        return app::door::serve(aio::app_version!());
    }
    let cfg = aio::config!();
    let Start::Run(dirs) = aio_shell::start(&cfg, aio::app_version!())? else { return Ok(()) };
    // The cells, served to aio apps on aio's local socket (proven callers), the 2 s probes and
    // sweeps, the engines reaped and the OpenAI-compatible address opened: app::boot.
    let cells = app::boot::boot(&cfg, &dirs)?;
    // The busy icon follows the broker from here, window shown or not.
    if let aio::Source::Local(b) = &cells.broker {
        app::busy::follow(b);
    }
    _ = pool::SOURCE.set(aio::Source::Local(cells.pool));
    _ = broker::SOURCE.set(cells.broker);
    _ = remote::SOURCE.set(aio::Source::Local(cells.remote));
    // A service other apps depend on: closing the window hides it; the tray's
    // Quit (or `ax stop`) ends aipro.
    let tray = Tray { tooltip: Some("aipro — local AI for aio apps"), close_to_tray: true, menu: &TRAY };
    let win = aio_shell::Window { width: 1280, height: 820, tray: Some(tray), ..aio_shell::Window::of(&cfg) };
    aio_shell::run(app::App, win, &dirs)
}

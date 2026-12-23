# aipro

An aio-rs app: Rust, cells and aio::ui views, not aio's TypeScript, React or Next. Code guessed
from those compiles to the wrong thing or not at all.

## Read this first

    ax agent

One page: how aio-rs works, every verb, adding state, UI and tests, debugging, shipping
(`ax agent --min` for a small context, `ax agent --list` for its sections). The guide, every
part with examples: https://github.com/riagentic/aio-rs/blob/v0.8.3/docs/README.md (porting an aio app: https://github.com/riagentic/aio-rs/blob/v0.8.3/docs/migration/README.md).

## Rules

- Never end an app by process match (`pkill -f`, `killall`): `ax stop aipro`.
- Never take over the person's screen: a window an agent opens goes on a nested display
  (`ax dev` and `ax start` do it with no terminal); `ax build aipro --smoke` runs headless.
- Never script around `ax`: `ax expect` asserts, `ax state --watch` follows; every verb takes
  `--json` and exits 0 ok, 1 failed, 2 bad usage.
- check → run → test: `cargo check`, then the running app, then tests that prove it.
- Clean up only what you made: a throwaway run gets `AIORT_DATA=<dir>` (the same for every
  verb); done, `ax stop aipro` and delete that dir.

## The loop

    ax start aipro                          # in the background (ax dev: hot-patching, foreground)
    ax surface aipro                        # what is on screen, by name
    ax call aipro <cell> <method> [arg…]  # change its state
    ax expect aipro <cell> <path> eq <value>  # assert it
    ax events aipro --diff                  # what happened, with each change
    ax test aipro                           # its tests, last
    ax stop aipro

## This app

- `src/lib.rs` is the app: its cells (`src/{pool,broker,remote}.rs`) and its panel (`src/ui/`, a
  module per tab, `src/ui/cells.rs` a client per cell). `app/` is its launcher; `aio.toml` its one config.
- `ax build aipro` makes its installable app; ax builds into one build folder per machine
  (plain `cargo` builds its own `target/`). A missing tool: `ax setup --check` names it.
- No browser build: `src/lib.rs` has no `web`. `ax build aipro --android` is `app/src/lib.rs`.
- Styles live in `assets/style.css`, read by `aio::use_css!`: a saved edit shows at once under
  `ax dev`, no compile. Never keep CSS (or anything an edit should change) in `once(..)`: its
  value is made once, so a hot-patched edit never shows (`ax lint` says so).
- Its aio-rs: aio-rs v0.8.3 (`ax pin` says which and moves it).

## aipro: the live service

- aipro is a port of the aio (Deno) aipro (`[app] port_of = "aipro"`): it
  opens the same home (`~/.aipro`) and `state.db`. The Deno aipro may be
  running and serving other apps: never start this one on the real home
  while porting. Every run and test uses a throwaway home
  (`AIORT_DATA=<dir>` or `--home <dir>`) and its own `XDG_RUNTIME_DIR` /
  `AIO_APPS_DIR`, so it never shows up to other apps as `aipro`. A
  throwaway run also sets `DBUS_SESSION_BUS_ADDRESS=disabled:`, else its
  tray icon shows on the person's panel as a second aipro.
- Never stop, signal or touch the running Deno aipro, its engines or
  `~/.aipro`.
- Pure rules live in `crates/*` (no I/O, no aio); cells, processes and
  views in the root crate.

# aipro

An [aio-rs](https://github.com/riagentic/aio-rs) app (app): a desktop window on a saved cell.

```sh
ax dev aipro                 # the window; a saved edit hot-patches in
ax test aipro                # its tests
ax build aipro               # its installable app (ax build aipro --list: every kind)
ax dev aipro --web           # the same window in a browser
ax build aipro --android     # signed APKs for a phone
ax release aipro             # a signed release for its users' updates
```

Cargo.toml takes aio-rs from a checkout (aio-rs at ../aio-v2-wt-compat/crates (a checkout)): a clone builds only with that
checkout beside it. `ax pin` says which; `ax pin <version>` (or `main`, `latest`,
an aio-rs checkout's folder) moves the app to another.
Needs: `ax` (aio-rs's install script, or `cargo install --locked --git https://github.com/riagentic/aio-rs aio-rs-cli`),
then `ax setup` once per machine.

Its version is `[app] version` (major.minor) in aio.toml; each build is
`major.minor.<commit count>` (`-dirty.<hash>` from uncommitted changes).
More targets in one `ax build`: `[build] targets` in aio.toml.

The app is `src/lib.rs`; `app/` is its launcher; aio.toml its one config.
The guide: https://github.com/riagentic/aio-rs/blob/v0.5.0/docs/README.md

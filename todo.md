# aipro: what is left

One line per request or finding; a line leaves when it is done on `main` or dropped. Done work is in
[CHANGELOG.md](CHANGELOG.md) and `git log`.

## 📦 Release

- [ ] Ship the libraries' notices with the bundle (found 2026-12-22)
- [ ] Make the repository ready to publish on GitHub: audit, fix bugs, tune, polish; do not push
  (asked 2026-12-25): audit fixes and docs done · waits for: the user (remove `todo.md` from git and its history?)
- [ ] Push `main` and the `v0.2.118` tag (asked 2026-12-22: not yet) · waits for: the user
- [ ] Next release (asked 2026-12-27): fold the todo-only and follow-up commits after `v0.2.118`, join
  the changelog's two "Fixed" lists, tag · waits for: the `runtimes` branch on `main`
- [ ] XTTS is non-commercial and its terms are accepted without asking (found 2026-12-22): keep it
  as a default or by name only (the two sessions heard different answers); add Supertonic 3, a
  Czech voice that allows business use (OpenRAIL-M)? · waits for: the user

## 🧠 Models and engines

- [ ] A new Strata from `--update-runtimes` installs and its setup script answers, but it has not
  loaded a model yet (found 2026-12-27)
- [ ] Qwen4 on Basalt often runs out of memory warming its image encoder on an almost empty 24 GB
  card, then waits and retries; the old build too (found 2026-12-27)
- [ ] Muse Glimmer's fast Basalt pack needs an empty card (512K context): keep it, or 256K to leave
  about 2 GB for other programs (found 2026-12-23) · waits for: the user
- [ ] Models cleanup, second round over the media models (asked 2026-12-15) · waits for: the user
- [ ] FITQ: is ~100 tok/s in a coding agent optimal? (asked 2026-12-15): prefill on long prompts,
  expert lines kept with and without the image room · in progress
- [ ] FITQ: everything the model can do (asked 2026-12-15): video input, PDF; the engine release
  lacks both libraries
- [ ] FITQ in qwen-fitq too: `--vision`, images in its chat (asked 2026-12-15)
- [ ] FITQ: download the engine and packs when missing: to decide
- [ ] Every Qwen4 capability a coding agent uses works through aipro (asked 2026-12-15) · in progress

## 🖥️ Panel

- [ ] The right bar shows an impossible average speed, 82593 tok/s (found 2026-12-27)
- [ ] Refine the whole UI (asked 2026-12-15): open: a request waiting on another's load says so
- [ ] Right bar with live metrics (asked 2026-12-15): charts, a VRAM map per card · in progress

## 🔴 Found by the 2026-12-22 audit, not fixed

- [ ] Two media requests let start together: pausing the one still waiting for the worker holds the
  other. The engine's pause should name its request
- [ ] A cancel during a transcript's translation, segment by segment, is ignored
- [ ] A blob uploaded again keeps its first age: it can go before its request runs
- [ ] `audio.effects` ignores `seed`, `steps`, `guidance`; `soundPrompt`, `soundNegative` do nothing
- [ ] A param the engine refuses is `failed` (HTTP 500), not `unsupported` (400)
- [ ] A cancelled video can leave temp files (`aipro-*`, `*.silent.mp4`)
- [ ] Remote apps have no pipelines (`open`, `beatSession`, `close`)
- [ ] The vendored EchoMimic code does not say which upstream commit it is
- [ ] Uploads have no idle timeout: a stalled client parks a blocking thread. The deadline belongs in
  aio-rs (`BodyReader`)

## 🧪 Tests and ops

- [ ] `state.db` (2026-12-22: 62 of 64 MB were free pages): check after some days that it stays
  small, then `VACUUM` it once with aipro stopped
- [ ] No test boots a ported store (a synthetic home has none of aio's own tables)
- [ ] A real model load on two GPUs, one with a monitor
- [ ] `cancelling`, `told`, `waited` are saved for no use: they would move out of the cell, as `runs`
- [ ] Forget the smoke-test app `aipro-cutover-check` in the panel
- [ ] Open the panel on the desk: `ax restart aipro --home <home> --display current`

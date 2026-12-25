# aipro: what is left

One line per request or finding; a line leaves when it is done on `main` or dropped. Done work is in
[CHANGELOG.md](CHANGELOG.md) and `git log`.

## 📦 Release

- [ ] Make the repository ready to publish on GitHub: audit, fix bugs, tune, polish; do not push
  (asked 2026-12-25): audit fixes and docs done · waits for: the user (licence; is `todo.md` public)
- [ ] `--update-runtimes`: newest llama.cpp, Strata, Basalt without recompiling aipro (asked
  2026-12-25): how they work now, is it doable: answered · waits for: the user (build it?)
- [ ] Push `main` and the `v0.2.118` tag (asked 2026-12-22: not yet) · waits for: the user
- [ ] Choose a licence for the repository, then ship the libraries' notices with the bundle (found
  2026-12-22) · waits for: the user
- [ ] XTTS is non-commercial and its terms are accepted without asking (found 2026-12-22): make it
  by name only, or ask once in the panel · waits for: the user

## 🧠 Models and engines

- [ ] Muse Glimmer's fast Basalt pack needs an empty card (512K context): keep it, or 256K to leave
  about 2 GB for other programs (found 2026-12-23) · waits for: the user
- [ ] GPUs occupied: still load the model, spilling to RAM (asked 2026-12-23) · in progress: a real
  spilled load is not yet tried · waits for: the user (OK to fill the GPUs for a test)
- [ ] Models cleanup, second round over the media models (asked 2026-12-15) · waits for: the user
- [ ] FITQ: is ~100 tok/s in a coding agent optimal? (asked 2026-12-15): prefill on long prompts,
  expert lines kept with and without the image room · in progress
- [ ] FITQ: everything the model can do (asked 2026-12-15): video input, PDF; the engine release
  lacks both libraries
- [ ] FITQ in qwen-fitq too: `--vision`, images in its chat (asked 2026-12-15)
- [ ] FITQ: download the engine and packs when missing: to decide
- [ ] Every Qwen4 capability a coding agent uses works through aipro (asked 2026-12-15) · in progress

## 🖥️ Panel

- [ ] Refine the whole UI (asked 2026-12-15): open: a request waiting on another's load says so
- [ ] Right bar with live metrics (asked 2026-12-15): charts, a VRAM map per card · in progress

## 🔴 Found by the 2026-12-22 audit, not fixed

- [ ] An app that dies leaves its queued requests running (up to a day); cancel them when its last
  link closes, with a grace for a reconnect: to decide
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

# Roadmap

What is open, one line each. Done work is in [CHANGELOG.md](CHANGELOG.md). Dates say when it was
asked or found.

## Now

- [ ] Every Qwen4 feature a coding agent uses works through aipro (2026-12-15)
- [ ] FITQ: faster coding agents: long prompts, expert lines kept with and without images (2026-12-15)
- [ ] Panel: live charts and a memory map per GPU in the right bar (2026-12-15)

## Next

- [ ] Panel: a request waiting for another model's load says so (2026-12-15)
- [ ] FITQ: video and PDF input; the engine's release lacks both libraries (2026-12-15)
- [ ] FITQ in qwen-fitq too: `--vision`, images in its chat (2026-12-15)
- [ ] Name the upstream commit of the vendored EchoMimic code (2026-12-22)

## To decide

- [ ] Add Supertonic 3 as the Czech voice: allows business use, runs on the CPU, read test sentences
  better than Piper and XTTS; its maker has ended development (2026-12-27)
- [ ] Media models: a second clean-up round (2026-12-15)
- [ ] FITQ: download the engine and packs when missing (2026-12-15)

## Known problems

- [ ] Qwen4 on Basalt often runs out of memory while its image encoder warms up on an almost empty
  24 GB card, then waits and retries (2026-12-27)
- [ ] XTTS fails on Czech text with a date like `14. března` (2026-12-27)
- [ ] The right bar can show an impossible average speed (2026-12-27)
- [ ] Pausing a media request that still waits for the worker holds the one that runs (2026-12-22)
- [ ] A cancel while a transcript is translated, segment by segment, is ignored (2026-12-22)
- [ ] A file uploaded again keeps its first age: it can go before its request runs (2026-12-22)
- [ ] `audio.effects` ignores `seed`, `steps`, `guidance`; `soundPrompt`, `soundNegative` do nothing
  (2026-12-22)
- [ ] A param the engine refuses is `failed` (HTTP 500), not `unsupported` (400) (2026-12-22)
- [ ] A cancelled video can leave temp files: `aipro-*`, `*.silent.mp4` (2026-12-22)
- [ ] Remote apps have no pipelines: `open`, `beatSession`, `close` (2026-12-22)
- [ ] Uploads have no idle timeout: a stalled client holds a thread; the fix belongs in aio-rs's
  `BodyReader` (2026-12-22)

## Not tested yet

- [ ] A Strata installed by `--update-runtimes` loading a model (2026-12-27)
- [ ] A real model load on two GPUs, one with a monitor (2026-12-22)
- [ ] A start on a store brought over from the Deno aipro (2026-12-22)

## Clean-up

- [ ] `cancelling`, `told` and `waited` are saved for no use: move them out of the cell (2026-12-22)

# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/): before 1.0.0 a minor version may break things.

## [Unreleased]

## [0.2.134] - 2026-12-27

The first published package.

### Added

- `aipro --licences`: the licence texts of aipro and of all software inside the program.

## [0.2.133] - 2026-12-27

### Added

- `aipro --update-runtimes`: the newest llama.cpp, Basalt and Strata without rebuilding aipro.
- Settings: context size, 64K to 512K. Models now load with 256K unless set higher (was up to
  512K), so Muse Glimmer's Basalt pack leaves about 2 GB of its card to other programs.
- `image.mesh`: a picture of one thing into a textured 3D model (GLB), on TRELLIS.2 4B through
  ComfyUI; a 14 GB download on first use. Short of GPU memory it makes a coarser mesh.

### Changed

- Busy GPUs no longer refuse an Ollama, media or music model: idle models are unloaded, and what
  still does not fit goes to RAM (slower). Media and music need 6 GB free on one GPU for that.
  Speech-to-text runs on the CPU then.
- XTTS v2, a voice for non-commercial use only, runs only for an app that names it
  (`media/xtts-v2`). Czech speech is Piper's otherwise; copying a voice in Czech needs XTTS by name.
- An app gone for a minute (crashed, closed) has its queued requests cancelled: they no longer run
  for nobody, up to a day later.
- The licence is Apache-2.0.

### Security

- A remote app can no longer name a file on this machine through `params.gemma`.
- The OpenAI address takes `image_url` as `data:`, `http:` or `https:` only, never a path.

### Fixed

- A model file named like `...gguf` is refused: cancelling its download could delete every model.
- Fetching a LoRA keeps the same free disk space as fetching a model.
- A damaged `remote-keys.json` or `catalog.json` is no longer overwritten by the next change.
- Speech-to-text builds with CUDA when `nvcc` is on PATH.
- Basalt running out of card memory while loading waits or uses the stand-in, instead of failing.
- Engines follow the latest releases: llama.cpp's newest build, Strata 0.2.42 (512K contexts for
  Flash-Next, Qwen3.6/Ornith, Gyro and Inkling families) and Basalt 0.11.0 (Qwen4's wider
  `--spec 32` window, Muse Glimmer's MXFP8 pack, the 2 GiB host RAM reserve).
- Chats no longer wait forever when other programs hold part of the GPU: with no room for Muse
  Glimmer's Basalt pack, its GGUF serves them on llama.cpp.
- Basalt finds CUDA 13's cuBLAS and cuBLASLt from the machine's toolkit or aipro's own download
  instead of failing to load `libcublasLt.so.13`.

## [0.2.118] - 2026-12-22

The first tagged release: the Rust port of aipro, on aio-rs 0.8.3. It opens the same home and
`state.db` as the Deno aipro, and answers the same callers.

### Added

- Text on Basalt, Strata and TensorFold besides llama.cpp, each model with the longest context its
  engine takes; Muse Glimmer 1.5 is the text default.
- OpenAI's API streams thinking, tool calls and usage as they come, reads images, says each model's
  `context_length`, and `finish_reason: "length"` when an answer was cut at its token limit.
- A panel with live GPU, memory and speed, one card per loaded model, and one Activity list.
- The door for apps on other machines: off by default, TLS, one key per app.

### Fixed

- A queued request cancelled as it could start no longer runs for nobody.
- Pausing a queued media request no longer holds another app's render.
- Cancelling a download no longer deletes a whole model, or one another app still fetches.
- aipro's own CUDA install of llama.cpp is used as CUDA; it is checked against GitHub's SHA-256 and
  never taken for whole when it was cut short.
- Basalt and TensorFold packs load without a CUDA build of llama.cpp; other builds start a model at
  its trained context.
- A broken GGUF file can no longer end aipro or fill the memory.
- A leftover pid file can no longer end another program that got the same pid.
- A model asked for while the cards were read is not unloaded; a LoRA two apps add at once is
  downloaded once; a model of the same name from another repository is refused, not swapped in.
- `state.db` no longer logs the whole request list with every request.
- An API key that looks like a real one is not kept as an app's name.
- A request with its input missing is `unsupported`, not `failed`.

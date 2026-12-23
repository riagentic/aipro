# aipro

One local service that runs AI models for every app on the machine. An app says what it needs
(`text.chat`, `image.generate`, `speech.say` …); aipro picks the model, downloads it, finds room on
the GPUs, queues the work fairly between apps and streams the answer.

- Text, vision, images, video, speech, music, sound effects, colorizing, 3D models and forecasts.
- Engines: llama.cpp, Basalt, Strata, TensorFold, whisper.cpp, ComfyUI/diffusers, ACE-Step; also
  models served by Ollama and LM Studio.
- aio apps call it as a peer; anything else through OpenAI's API at `http://127.0.0.1:7844/v1`.
- Other machines only through the door: off by default, TLS, one key per app.

How to call it: [docs/client.md](docs/client.md), or `aipro --help`. What changed:
[CHANGELOG.md](CHANGELOG.md).

## Build

Linux with an NVIDIA GPU is what it is made for and tested on. Needs `ax`, the
[aio-rs](https://github.com/riagentic/aio-rs) tool
(`cargo install --locked --git https://github.com/riagentic/aio-rs aio-rs-cli`), then `ax setup` once.

```sh
ax dev aipro                 # the window; a saved edit hot-patches in
ax test aipro                # its tests
ax build aipro --ship        # its installable app, in dist/
```

The app is `src/lib.rs` (cells and panel), its launcher `app/`, its pure rules and engines
`crates/`, its one config `aio.toml`. Its version is `[app] version` plus the commit count.
It is built on aio-rs v0.8.3 (`ax pin` says which and moves it).
The aio-rs guide: https://github.com/riagentic/aio-rs/blob/v0.8.3/docs/README.md

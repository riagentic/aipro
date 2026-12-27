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

## Requirements

- Linux, x86_64, an NVIDIA GPU with its driver.
- `tar`, `ffmpeg`, [`uv`](https://docs.astral.sh/uv/) (speech, forecast, images and video).
- `git`, `cmake`, a C++ compiler (speech-to-text is built on first use; CUDA if `nvcc` is found).
- Disk: models are large, from about 2.5 GB for the smallest chat model to over 100 GB.

## What gets installed for you

| Engine | For | What you need to do |
| --- | --- | --- |
| llama.cpp | text, vision | nothing: the newest release is downloaded when none runs |
| whisper.cpp | speech to text | nothing: built on first use |
| diffusers / ComfyUI, speech, forecast | images, video, voices, 3D, forecasts | install `uv` |
| TensorFold | FITQ packs | bring the pack and drafter; the engine is downloaded |
| Strata, Basalt | very large models | run `aipro --update-runtimes` once |
| ACE-Step | music | install it yourself, set `AIPRO_MUSIC_ROOT` |
| colorizer | colorizing | needs a checkout that is not public yet |
| Ollama, LM Studio | their models | used when running |

Vision has no model to download in the catalog yet: use one from Ollama or LM Studio, your own
GGUF, or `hf:owner/repo`.

## Updating engines

`aipro --update-runtimes` installs the newest llama.cpp, Basalt and Strata releases without
rebuilding aipro (Basalt and Strata need `uv`). Each version gets its own folder under
`~/.aipro/engines` and is used only once it starts; restart aipro to take it. For Basalt and
Strata, delete `engines/<name>/current` to go back to your own build.

## Model licences

aipro downloads models on demand and does not ask about their terms. Read them before any
commercial use. Non-commercial among the defaults or built-ins: XTTS v2 (Czech speech, CPML;
only for an app that names it, which accepts its terms), Qwen-Image 2.1 (image editing), MMAudio (sound effects), MMS voices. Video
models such as LTX, Hunyuan and Krea have their own community licences.

## Install

Linux x64: download the `.tar.gz` from [Releases](https://github.com/riagentic/aipro/releases), unpack
it and run its `install.sh`. `aipro --licences` prints the licences of everything inside.

## Build

Linux with an NVIDIA GPU is what it is made for and tested on. Needs `ax`, the
[aio-rs](https://github.com/riagentic/aio-rs) tool
(`cargo install --locked --git https://github.com/riagentic/aio-rs aio-rs-cli`), then `ax setup` once.

```sh
git clone https://github.com/riagentic/aipro && cd aipro
ax dev aipro                 # the window; a saved edit hot-patches in
ax test aipro                # its tests
ax build aipro --ship        # its installable app, in dist/
```

A first question, once it runs (the first one downloads a model):

```sh
curl http://127.0.0.1:7844/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Hello"}]}'
```

The app is `src/lib.rs` (cells and panel), its launcher `app/`, its pure rules and engines
`crates/`, its one config `aio.toml`. Its version is `[app] version` plus the commit count.
It is built on aio-rs v0.8.3 (`ax pin` says which and moves it).
The aio-rs guide: https://github.com/riagentic/aio-rs/blob/v0.8.3/docs/README.md

## Roadmap

Open work and known problems: [todo.md](todo.md).

## Licence

[Apache-2.0](LICENSE). Third-party code: [THIRD_PARTY.md](THIRD_PARTY.md).

# aipro — the local AI provider for aio apps

aipro owns every AI model on this machine. Your app says what it needs; aipro
picks, downloads, loads and shares the model, and answers with a result or a
clear refusal. Your app keeps its own pipeline, prompts and output handling.

- Local by default. Paid cloud AI only when you ask (`paid: true`).
- Never overcommits the GPU: a GPU with a monitor keeps 4 GB free (Settings), and aipro loads on a GPU without a monitor first.
- Works alone. Reuses Ollama, LM Studio and llama.cpp models when present;
  downloads what is missing into ~/.aipro/models.

## Run

    aipro            # the app (monitor: requests, tasks, models)
    aipro --help

Your app needs aio v1.0.24-beta or later (`peer()`): `am pin latest`.

## Use — aio's peer(): nothing to import from aipro

```ts
import { peer } from "aio/server";
import type { Broker } from "./peers/aipro.ts";  // am peer aipro --types=src/peers/aipro.ts

const p = await peer("aipro", { ackTimeoutMs: 0 }); // null → aipro not running
const r = await p?.cell<Broker>("broker").ask(
  "my-app",                                       // your appId
  { task: "text.translate" },                     // the need
  { v: 1, input: { text: "Dobrý den", to: "English" } },
);
if (r?.ok) use(r.output.value);                   // "Good day"; r.served: what did it
else show(r?.reason ?? "aipro is not running");   // busy · unsupported · failed
```

- Server side only (`*.server.ts`, or a dynamic import from server code).
- Keep `p` open for the app's life; `p.close()` on shutdown.
- Your appId is proven (aio `peer` from inside your running app): aipro
  refuses an `ask` made in another app's name, and drops your leases when you
  disconnect; away for a minute, your queued requests are cancelled. Only the client methods below are callable, and `p.state`
  shows only your own requests and leases.

### Broker methods

| method                                  | does                                                |
| --------------------------------------- | --------------------------------------------------- |
| `ask(who, need, req, priority?)`        | one call, whole job → `Response`                    |
| `capabilities()`                        | what this machine can serve → `Capability[]`        |
| `models(task?)`                         | the models it can run, default first → `ModelInfo[]` |
| `connect(who, need, priority?)`         | hold a model for many runs → `Grant` (a lease)      |
| `open(who, pipeline, priority?)`        | hold SEVERAL models together, all or nothing → `SessionGrant` (see Pipelines) |
| `beatSession(id)` · `close(id)`         | keep a whole pipeline alive · let it go             |
| `run(leaseId, req)`                     | one request on a lease → `Response`                 |
| `beat(leaseId)` · `release(leaseId)`    | keep a lease alive (every 10 s; lapses after 30 s) · end it |
| `cancel(reqId)`                         | stop a running request                              |
| `pause(reqId, on)`                      | hold a running media request between steps (weights stay loaded) · resume |
| `tokens(model, prompt)`                 | how much of a prompt a media model reads → `{ count, limit }` |
| `download(model)`                       | fetch a model (+ what it needs) before first use; stream it for progress |
| `loras()` · `addLora(src)` · `removeLora(name)` | the LoRAs aipro holds → `LoraFile[]` · fetch one (URL or `owner/repo:file`) · delete one |

`req` = `{ v: 1, id?, input, params? }`. Set `id` to follow progress or cancel.

- `p` is null → aipro is not running: treat it as `unsupported`.

### Discover the contract — from the running aipro

```sh
am peer aipro --types=src/peers/aipro.ts   # saves aipro's types into YOUR app
```

- `Broker`, `Need`, `Request`, `Response`, `Served`, `Req`, … — re-run to refresh.
- At runtime: `await p.describe()` → the methods you may call, plus the types.
- No types wanted? `p.call("broker", "ask", "my-app", need, req)` is the same call.

## Need — what you ask for

`ask(who, need, req)` / `connect(who, need)`, need = `{ task?, model?, strict?, quality?, paid? }`

| you send                         | aipro does                                            | served.why        |
| -------------------------------- | ----------------------------------------------------- | ----------------- |
| `{ task }`                       | the task's default model (Default Models tab)         | pinned · shared · quality |
| `{ task, quality }`              | the cheapest model reaching that quality, else the best here + a note | quality |
| `{ model }`                      | that model                                            | asked             |
| `{ task, model }`                | that model; if it can't, the task default + a note    | asked · fallback  |
| `{ model, strict: true }`        | exactly that model, or a refusal (+ why)              | asked             |
| `{ …, paid: true }`              | paid cloud models may serve it too                    | —                 |

- Tasks: text.chat · text.translate · text.classify · text.code · text.reason · vision.read · image.generate · image.edit · image.colorize · image.upscale · image.mesh · video.generate · video.animate · video.talk · video.colorize · video.upscale · video.interpolate · speech.transcribe · speech.say · speech.clone · speech.convert · audio.music · audio.effects · data.forecast — one task = one input shape = one default
  model. The older names (`text`, `translate`, `image`, `video` …) still
  work: any model of that kind, as before — prefer the task ids.
- Quality: `low` · `normal` · `best` — a minimum. Default `normal`; the
  first model reaching it wins: the task's default → loaded → on disk →
  download.
- Model ids: `<engine>/<name>`, e.g. `llama/Hy-MT2-30B-A3B-Q4_K_M`,
  `ollama/gemma4:12b` — or `hf:owner/repo` for any Hugging Face model (below).
- Without `strict` a named model is your preference; with it, a demand. Send
  `strict: true` whenever your params are tuned for that model (steps,
  LoRAs, `quant`) — a fallback model would run them badly.
- `byName` models (`models()`) are never a plain task's pick: the user's own
  checkpoints, adult-tuned models, XTTS — ask for them by id (lip-sync: the
  `video.talk` task).
- `priority`: `"interactive"` (default) or `"background"`.
- `ai.capabilities()` → `[{ task, label, about, takes, gives, qualities,
  now, paidOnly, defaults }]` — every task this machine serves, explained;
  ask before offering a feature in your UI. `now`: a model here can do it
  (a request may still wait its turn — never show it as "offline").
  `defaults`: the model each quality gets now.

### Choosing a model — in this order

1. **The default** — send `{ task }` (+ `quality`) and no model. Best by far:
   apps share the models already in memory, and GPU memory is the scarce
   thing. The user can change a task's default in aipro (Default Models tab).
2. **A model already on disk** — `models(task)` lists what this machine can
   run: `defaultFor`, `state` (loaded · on disk · download), `tiers`,
   `sizeB`, `needB` (GPU memory). Name one in `need.model`.
3. **Anything this machine can run** — name a Hugging Face model; aipro adds
   it to its catalog and downloads it on first use (progress as `phase:
   "download"`; send `wait`):

   | need.model                    | gets                                  |
   | ----------------------------- | ------------------------------------- |
   | `hf:owner/repo`               | its Q4_K_M GGUF (+ its vision adapter); a diffusers pipeline (image · video): the whole repo |
   | `hf:owner/repo:Q8_0`          | that quant                            |
   | `hf:owner/repo/path/file`     | that file: `.gguf`, whisper `ggml-*.bin`, Piper `.onnx` |

   Refused (`unsupported` + why) when it would not fit this machine's GPU
   memory + RAM, the disk would drop under max(10 GB, 5%) free, the repo is
   private or gated, or aipro has no engine for the file. With a `task`
   and no `strict`, the default serves instead and `served.note` says why.

Name a model only when the default can't do the job — each extra model costs
GPU memory every app shares.

## Pipelines — several models resident at once (voice-to-voice)

aipro normally keeps one model warm and swaps when another is asked for — that
is how the GPU is shared. A voice-to-voice loop cannot survive a swap between
its stages: the ear would be unloaded before the reply is spoken. `open` holds
a set instead:

```ts
const g = await broker.open("my-app", { preset: "voice", lang: "en" });
if (!g.ok) return show(g.reason);            // busy · unsupported, up front
const [ears, mouth, voice] = g.session.leases; // one lease per stage, in order

const said = await broker.run(ears.id, { v: 1, input: { audio: rec } });
const reply = await broker.run(mouth.id, {
  v: 1,
  input: { text: transcriptText(said) },      // your prompt, your history
});
const wav = await broker.run(voice.id, {
  v: 1,
  input: { text: replyText(reply), lang: "en" },
});
```

- `{ preset: "voice" }` = `speech.transcribe` + `text.chat` + `speech.say`
  (one need each; `lang` and `quality` reach the stages that take them).
- `{ needs: [{ task }, …] }` = your own stages, in order — e.g.
  `speech.clone` instead of `speech.say` to answer in a cloned voice.
- **All or nothing**: every stage gets a model, or nothing is held and the
  refusal names the set — `unsupported` when this machine can never hold them
  together (with the sizes), `busy` while it cannot right now.
- **Pinned**: while the session lives aipro never frees its models to load
  anything else — that is the whole difference from three `connect` calls,
  whose models may be swapped for the room.
- Keep it alive with `beatSession(id)` every 10 s (or beat each lease); the
  set lapses with its leases after 30 s. `close(id)` lets it go at once.
- `session.needB`: the GPU memory the set keeps. CPU stages (Kokoro · Piper
  voices, forecasts) keep none; whisper and the LLM keep theirs.
- Each stage's first run is a cold load (seconds to minutes); then it stays
  resident, so a conversation pays it once.
- Hold a pipeline only while the pipeline runs. For one-off work an `ask`
  leaves the GPU free for every other app.

## Input — one flat object per task

| task | input | output (`r.output`) |
| ---- | ----- | -------------------- |
| text.chat | { messages } or { text } — write · fix · reply · summarize · extract | value: string |
| text.translate | { text, to, from? } | value: string |
| text.classify | { text, labels } | value: { label \| null, raw } |
| text.code | { messages } (agentic coding) | value: string · with params.tools: { text, tool_calls } |
| text.reason | { messages } (expert questions) | value: string |
| vision.read | { messages } (images: file paths) or { text, image } | value: string |
| image.generate | { prompt, negative? } | files: one PNG; meta: { seed, width, height, asked?, notice? } |
| image.edit | { image, prompt, negative? } | files: one PNG |
| image.colorize | { image } (black and white) | files: one PNG |
| image.upscale | { image } (params.scale: 1–4, default 2) | files: one PNG; meta: { width, height, scale } |
| image.mesh | { image } (one thing, whole, on a plain background; params.faces: 5000–500000, default 200000; params.texture: 1024 · 2048 · 4096, default 2048) | files: one GLB (y up, colour, roughness and normal maps); meta: { seed, faces, texture } |
| video.generate | { prompt, negative? } | files: one MP4; meta: { seed, width, height, asked?, frames, fps, secs, sound } |
| video.animate | { image, prompt, negative? } (image: the first frame) | files: one MP4 |
| video.talk | { image, audio, prompt? } (image: the face; audio: the spoken line) | files: one MP4 |
| video.colorize | { video } (black and white; its sound is kept) | files: one MP4; meta: { pipeline, secs } |
| video.upscale | { video } (params.scale: 1–4, default 2; its sound is kept) | files: one MP4; meta: { width, height, scale, frames, fps } |
| video.interpolate | { video } (params.multiplier: 2–8 frames per frame, default 2; its sound is kept) | files: one MP4; meta: { frames, fps } |
| speech.transcribe | { audio, lang? } (any format ffmpeg reads) | value: { text, lang, segments: [{ start, end, text, words: [{ word, start, end, p }] }] } (seconds; p: confidence 0..1; translate: true → text in English, words as spoken) |
| speech.say | { text, lang, voice? } (voice: a voice name) | files: one WAV; meta: { secs, voice, lang } |
| speech.clone | { text, lang, voice } (voice: a short recording) | files: one WAV |
| speech.convert | { audio, voice } (audio: what is said, any language; voice: a short recording of the new voice) | files: one WAV; meta: { secs } |
| audio.music | { prompt, lyrics? } | files: [{ path, mime, blob, meta }] |
| audio.effects | { prompt, negative?, video? } (video: score this clip) | files: one WAV; meta: { secs } |
| data.forecast | { series, horizon? } (series: past values, oldest first, evenly spaced; horizon: how many next, default 12) | value: { forecast, low, high } (each horizon numbers: median, 10% and 90% quantiles) |

- messages: `[{ role: "system" | "user" | "assistant" | "tool", content, images?, tool_calls?, tool_call_id? }]`
- File outputs: `path` (~/.aipro/outputs) and `blob` — see Files below.

## Params — per request, optional

Only settings that work on an already-loaded model. aipro sets good defaults;
yours override them. Anything else (context size, GPU layers, quantization)
is refused — aipro manages loading.

    broker.ask("my-app", need, { v: 1, input, params: { temperature: 0.2, seed: 7 } })

- text.* · vision.read: temperature, top_p, top_k, min_p, seed, max_tokens, stop, presence_penalty, frequency_penalty, repeat_penalty, response_format, reasoning_effort, logit_bias, tools, tool_choice, parallel_tool_calls
  - Tools (OpenAI's shape): send `params.tools`; the reply is `{ text,
    tool_calls }`. Run each call, add the assistant turn with its
    `tool_calls` and one `{ role: "tool", tool_call_id, content }` per
    answer, and ask again until `tool_calls` is empty.
  - Context, prompt and answer together: the panel's context size (256K unless changed), or less
    where the model's engine takes less
    (TensorFold 256K, Strata up to 512K, Basalt the pack's own, a GGUF its trained
    window, less when memory runs out); the translation and labelling
    defaults 16K.
    `GET /v1/models` says each row's `context_length` (a task: the model it
    picks now; loaded: what it was started with).
- audio.music: audio_duration, inference_steps, guidance_scale, seed, use_random_seed, bpm, key_scale, time_signature, vocal_language, thinking, batch_size, shift, use_adg
- speech.say · speech.clone: speed
- image.generate · image.edit: seed, steps, guidance, width, height, sampler, clipSkip, quant, loras
- video.generate · video.animate · video.talk: seed, steps, guidance, width, height, seconds, quant, loras, sound, soundPrompt, soundNegative, soundGuidance, soundModality, gemma
- image.colorize · video.colorize: ddcolor_model, quality, input_size (ddcolor_model: artistic · large · modelscope · tiny; quality: draft · normal · best; input_size: 512 · 1024; an image uses ddcolor_model only)
- image.upscale · video.upscale: seed, scale (scale: 1–4, default 2 — lowered so the result stays within 4K)
- image.mesh: seed, faces, texture (another seed: another guess at the sides the picture hides)
- video.interpolate: multiplier (2–8 frames for each one, default 2: 30 → 60 fps)
- speech.convert, data.forecast: none (data.forecast: `input.horizon`, default 12)
- audio.effects: seed, steps, guidance, seconds (seconds: default 8; with `video`, the clip's length)
- speech.transcribe: temperature, translate, prompt (`translate: true` = into English; `prompt` = names and spellings to expect)

### Languages

- **speech**: send `lang` ("cs", "en", "de" …). aipro picks a voice that speaks
  it — Kokoro (en, es, fr, it, pt, hi, ja, zh; natural) or Piper (one voice per
  language; light) — and downloads one the first time a language is asked.
  `voice` names a Kokoro voice ("af_heart", "bf_emma" …); leave it out for
  the language's default. No voice for the language → `unsupported`, with the
  languages there are. Normal speech runs on the CPU: no GPU memory.
  `quality: "best"` → Chatterbox (23 languages, no Czech) on the GPU;
  `voice` = a short WAV of someone speaking → that voice. XTTS (17, with
  Czech) is for non-commercial use, so only by name: `model: "media/xtts-v2"`.
  Naming it accepts its licence (CPML).

### Images, video, sound — the media engine (NVIDIA GPU)

aipro runs the model; everything after it is yours (enlarging, mixing,
joining clips, saving). It fits each model itself: on one GPU, across two,
or streamed from RAM — slower, never refused for size.

- **image**: Chroma1-HD · Z-Image Turbo · Qwen-Image (2.1 edits: pass
  `image`, only editing models qualify — `ask` sets `need.edit`).
- **video**: from `image` as the first frame (none → aipro makes one from
  the prompt). Wan 2.2 · HunyuanVideo 1.5 · LTX-2.x (LTX makes its own sound
  — `sound: false` mutes it) · EchoMimic lip-sync: `{ image, audio }`,
  the clip is the line's length and comes back silent (lay the line on it).
- **audio**: MMAudio — sound effects from the prompt, or a soundtrack scored
  to `video`.
- **speech**: XTTS · Chatterbox · MMS (one voice per language) on the GPU.
- Size: ask `width`/`height`; aipro renders the size the model draws
  well (its pixel budget, its grid) and says so — `meta.asked` is set when
  that is smaller than you asked: enlarge it yourself. No size: the model's
  own (with `image`, its shape).
- Length: `seconds` (default 5). Past what a model makes in one pass, aipro
  renders passes, each from the last frame of the one before.
- Steps, guidance: the model's own unless you send them. `sampler`,
  `clipSkip` (diffusers models), `quant`: auto · fp8 · fp8w · nf4.
- `loras: [{ name, strength? }]` — names from `loras()` (each lists the
  models it attaches to). A distillation LoRA sets its own steps, no CFG.
- `models(task)` → `spec` per media model: pixel budget, size grid, fps,
  frames per pass, default steps — what to plan a UI with.
- Your own checkpoints: `~/.aipro/models/checkpoints/*.safetensors` (SDXL,
  SD, FLUX, LTX-2 …) — each becomes `media/ckpt:<file>`, by name only.
  LoRAs: `~/.aipro/models/loras` or `addLora`.
- Minutes per clip: stream it (`step`/`steps`, `mode`: vram · hybrid ·
  ram), `pause`/`cancel` by your `req.id`.
- Some models limit use (non-commercial, regional): `models()` shows
  `license`.
- **transcribe**: `lang` is a hint; leave it out and whisper detects it.

## Served — what to show in your UI

Every result (`r.served`) and every lease (`lease.served`):

```ts
{ model: "llama/Qwen3-4B-Instruct-2507-Q4_K_M", name, engine: "llama",
  task: "text.translate", why: "quality", note: "",   // note: fallback reasons
  tier: "normal", paid: false, loaded: true,          // loaded false = cold start
  sizeB: 2497281120, params: "4B", quant: "Q4_K_M" }
```

## Answers — always one of these

| answer                        | meaning                                   | your app                        |
| ----------------------------- | ----------------------------------------- | ------------------------------- |
| `{ ok: true, output, served, ms }` | done                               | use it                          |
| `{ ok: false, kind: "busy" }`        | its wait ran out (the user's queue limit, or `wait: 0`) | show `reason`; ask again only if the user wants |
| `{ ok: false, kind: "unsupported" }` | can't here: no model, input missing, aipro off | tell the user `reason` |
| `{ ok: false, kind: "failed" }`      | the model broke mid-run, or refused a param | show `reason`; retry once        |

`reason` is always a plain sentence for humans.

### Busy, because the user decides who comes first

The aipro user orders apps by priority, and can pause an app or serve one app
alone. Waiting apps take turns **2:1 down the order** — each gets twice the
starts of the next app below it — so a flooding app slows the others but
never shuts them out. Five rules, so every wait has one reason:

- `"paused in aipro"` · `"aipro serves only <app> right now"` — your new
  work queues until the user resumes you; your running requests finish.
- **started work is never stopped** — a 4-hour video runs to its end, for
  any app. Others wait.
- **a loaded model serves its whole queue first** — requests for it go
  ahead of earlier ones for a model not loaded, so ten requests alternating
  A, B, A, B… cost one swap, not ten.
- **order is not promised** — aipro runs requests in the order that is
  fastest. The one promise: your requests for one model start in the order
  you sent them. Need more? No batch API — the language has it:
  - step 2 needs step 1's answer → `await` step 1, then send step 2
  - results in order → send all at once; `Promise.all` keeps your order
  - steps must run in order → `await` each before sending the next
- **a loaded model stays loaded** — aipro never unloads one because it sat
  idle: a big model costs minutes to load, and the next call would pay it
  again. It goes only when a request for another model needs its room, or
  when you unload it.
- **and it gets a turn** — 3 × its swap cost G (G = its unload + load time,
  measured; until then 10 s per GB). Only once a request for another model
  has waited that long — counted from the load — does it take no new work,
  finish what runs, and go. Kept G after another app used it (your own last
  use does not hold it against you), so a 60-second load is not undone for
  one small request. Your queued request's `note` says what it waits for.
- a text model too big for the free GPU memory runs **hybrid** — the GPUs
  take what fits, RAM the rest (slower; progress says `mode: "hybrid"`).
  One hybrid model at a time; a load that still runs out of memory retries
  with less on the GPUs or a shorter context, and aipro remembers what worked.

### aipro queues it — `wait`

```ts
broker.ask("my-app", need, { v: 1, input })           // waits for its turn, up to the user's limit (default 1 day)
broker.ask("my-app", need, { v: 1, input, wait: 0 })  // busy at once if there is no room (a "try now" button)
```

**Be patient.** An answer may come in a second or in hours: a heavy job (a
video colourised for hours) can hold the GPU memory a text model needs. Send
no `wait` and set no timer of your own on `ask` / `run` (`ackTimeoutMs:
0`); show the queued `note` and let your user cancel. `wait` is only for
work worthless after a deadline.

- No room now → the request waits in aipro as **queued** and starts on its
  app's turn (2:1 down the user's order) the moment there is room. The user can
  move it to the front or back, or drop it (Requests tab).
- Still no room at the deadline → `busy`. The deadline is never past the
  user's queue limit (Settings).
- `cancel(id)` takes a queued request out. Needs `peer(…, { ackTimeoutMs: 0 })`.
- Never spin on `busy`: let aipro queue it — it then knows the demand and
  serves the most important app first. Show the `reason` to your user.

## Streaming, progress and cancel

```ts
const id = crypto.randomUUID();
const s = p.stream<Chunk, Response>("broker", "ask", "my-app", need, { v: 1, id, input });
for await (const c of s) {
  if (c.type === "delta") show(c.text);                             // text as it is generated
  else bar(c.pct, c.phase, c.note, c.rate, c.avg, c.unit);          // progress
}
const r = await s.result;                             // the full Response, as with call()
await p.call("broker", "cancel", id);                 // from elsewhere
```

- Chunks reach only your call. Same method, same result: `call()` simply gets no chunks.
- `pct`: 0..1, -1 = unknown. `phase`: install · download · load · run · generate · save …
- `rate` now / `avg` so far, in `unit`: tok/s · texts/s · ×realtime.
- Media: `step`/`steps` (the sampler's, all passes) and `mode` — where it
  runs: vram (on the GPUs) · hybrid (streamed from RAM) · ram.
- A first run may download a model (GBs) — show the phase and pct.
- Without streaming: `p.state.broker.reqs` holds your live requests (by `id`).

## Files — paths here, blobs from anywhere

```ts
const { id } = await p.upload((await Deno.open("photo.jpg")).readable);
const r = await broker.ask("my-app", { task: "vision.read" },
  { v: 1, input: { image: `blob:${id}`, text: "What is this?" } });

// file outputs (music, images, …): r.output.files = [{ path, mime, blob, meta }]
await (await p.blob(file.blob)).pipeTo((await Deno.create("out.mp3")).writable);
```

- `image` · `audio` · `video` · `voice` · `messages[].images`: a local path, or `"blob:<id>"`.
- On this machine a path is fastest; a blob works from anywhere.
- Output `blob` is set for remote callers (the door) only — on this machine
  read `path` (move it: it is yours, no second copy is kept).
- aipro keeps blobs for 24 h — fetch what you keep. Output files stay in
  `~/.aipro/outputs` until you move or delete them.

## From another machine — the door

aipro's machine: Settings → *Apps on other machines* → **Allow**, then
**New key** for `<app>@<machine>` (e.g. `isay@laptop`). The key shows once;
aipro keeps only its hash. Off by default: aipro itself never listens on the
network — a separate door process does, with TLS and one key per app.

```ts
// the other machine — trust the door's certificate first:
// DENO_CERT=<its root.pem> (the folder is in that Settings section)
const p = await peer("https://<aipro-host>:7843", { token: KEY, ackTimeoutMs: 0 });
const door = p!.cell<Broker>("door");          // aipro's broker methods
const r = await door.ask("isay@laptop", { task: "text.translate" }, req);  // who = your key's name

// files: no shared disk — bytes go up and come back over HTTPS, with the key
const auth = { authorization: `Bearer ${KEY}` };
const { id } = await (await fetch(`${url}/upload`, { method: "POST", headers: auth, body })).json();
// input: { audio: `blob:${id}` } · output: fetch(`${url}/blob/${file.blob}`, { headers: auth })
```

- Same contract and answers as locally, but for pipelines (`open`), which are
  local only; `peer.stream` gives progress too.
- `who` must be your key's name; anything else is refused.
- Revoke a key in Settings: it stops working at once (live connections end).
- Remote apps appear in the Apps tab as `<app>@<machine>`, ordered like any app.

## Tests — no aipro needed

Your code calls `Broker` methods; a test hands it a fake one:

```ts
const fake: Pick<Broker, "ask"> = {
  ask: (_who, need) => ({ v: 1, ok: true, id: "t", ms: 0, served: { ...SERVED, task: need.task! },
    output: { kind: "value", value: "Hello" } }),
};
const busy: Pick<Broker, "ask"> = { ask: () => ({ v: 1, ok: false, kind: "busy", reason: "test" }) };
```

Or run both apps for real in one test: aio `testApps`.

## Programs that are not aio apps — OpenAI's API

Coding agents, editors and scripts that speak OpenAI's API use
`http://127.0.0.1:7844/v1` (this machine only). Every call is an ordinary
`ask`: it waits its turn in the queue, with no deadline; a client that
hangs up cancels it.

| Endpoint                        | Task                                   |
| ------------------------------- | -------------------------------------- |
| `POST /v1/chat/completions`     | `model`: a task id (`text.code` …), an aipro model id, or anything else → `text.chat`; a picture → `vision.read`. `stream`, `tools` |
| `GET /v1/models`                | the task ids, then the text models      |
| `POST /v1/audio/transcriptions` | `speech.transcribe` (`response_format`: json · text · verbose_json) |
| `POST /v1/audio/translations`   | `speech.transcribe` into English    |
| `POST /v1/audio/speech`         | `speech.say` → WAV (`lang`: an aipro extra, default "en") |
| `GET /v1/audio/voices`          | the voices `speech` takes: `{ voices, details }` |

- The API key names the caller in aipro's Apps tab (`my-agent`); it is
  not a password — the address is local.
- An answer cut at its token limit ends with `finish_reason: "length"`.
- While a streamed call waits, aipro sends SSE comments (`: queue …`):
  clients skip them, and the connection stays open.

## Best practice

- `ask` for one-off work; `connect` + `run` when you call many times in a row.
- Ask by task, not model, unless you truly need one model. aipro then shares
  one loaded model across apps and picks for this machine.
- Need a minimum? Send `quality`, read `served.tier` and `served.note`.
- Show `served.name` and `why` in your UI; show progress for cold starts.
- Keep one lease (`connect`) for many runs.
- Wait your turn: no `wait`, no timeout of your own — aipro queues it.
- Import nothing from aipro: `peer("aipro")` + the saved types are the contract.
- Never call Ollama / LM Studio directly — then aipro can't keep the GPU safe.

"""LTX-2: video and its own soundtrack, from one file.

Two things make this model need an adapter of its own rather than the generic
single-file path in `engine.load_pipeline`.

**It generates sound.** Every transformer block carries an audio half —
`audio_attn`, `audio_to_video_attn`, `video_to_audio_attn` — and the file ships
an audio VAE and a vocoder alongside the video VAE. The pipeline returns
`{frames, audio}` from a single denoising run, so the sound is not a separate
model laid over the picture afterwards: it is generated *with* it, from the same
latents, which is why it lines up with what is on screen. Every other video
model here is deaf and has its soundtrack scored on by MMAudio.

**The checkpoints people download are packaged for ComfyUI.** Civitai's LTX-2
merges store each big weight as `float8_e4m3` with its dequantisation factor in
a sibling `.weight_scale` tensor, plus a `.comfy_quant` marker. diffusers reads
neither: handed this file directly it would load the float8 bytes *as* the
weights and render noise. So the state dict is un-packed here first — the
scales applied, the markers dropped — and diffusers is handed something it
understands.

The reference repo supplies what a checkpoint cannot contain: the text encoder,
its tokenizer, the connectors and the scheduler. That is a large download the
first time (the text encoder alone is ~49 GB), which the model row says before
anything is selected.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from typing import Any, Callable

# Classifier-free guidance for the audio half: the authors' number.
#
# 7.0 measured terribly here once — track levels between -41 and -88 dBFS —
# and was lowered to 4.0 on that evidence. The measurement was real but the
# blame was wrong, twice over: the runs were made on a merge whose audio
# weights an image-only LoRA had scribbled across (see `restore_audio_half`),
# and against an EMPTY negative prompt, so the guidance was extrapolating away
# from a meaningless unconditional. Guidance was never the broken link; it was
# amplifying two other broken links. With official audio weights restored and
# a real negative to push against, the published pair applies: 3.0 video,
# 7.0 audio.
#
# Still exposed as a field, because sweeping it is how the two real bugs were
# found at all.
AUDIO_GUIDANCE = 7.0

# What CFG pushes away from when the user leaves the negative prompt empty.
#
# Not optional decoration: with `audio_guidance_scale` at 7, the sample is
# pulled 6x the distance from the unconditional prediction — and the
# unconditional for an empty string is "whatever the model does with no
# instructions", which for this family is music or broadband noise. Guiding
# hard away from nothing in particular is how a track ends up as loud hiss.
# The visual terms are the official LTX-2 README negative; the audio terms
# name the failure modes measured here. "music" is deliberately absent — a
# scored background is something this model does well and users liked.
DEFAULT_NEGATIVE = (
    "shaky, glitchy, low quality, worst quality, deformed, distorted, "
    "disfigured, motion smear, motion artifacts, fused fingers, bad anatomy, "
    "weird hand, ugly, transition, static, blurry, noisy audio, distorted "
    "audio, muffled audio, static noise, buzzing, hum, white noise"
)

# Modality-isolation guidance: the authors' 3.0 for LTX-2.3, and OFF by default
# here because on this family of merges it has never been what produced a voice.
#
# The honest record, because it was read wrong twice. It pushes the sample away
# from what the model predicts with audio-video cross attention disabled. At 10
# steps with audio guidance at 7 it emptied the track — -101 dBFS. At 40 steps
# it measured well on envelope and spectrum, which looked like the answer until
# the runs were rated by ear: the intelligible one had this OFF, at 10 steps,
# and the 40-step runs with it on were rated noise. Spectral shape is not
# intelligibility, and this was a lesson in not scoring audio by proxy.
#
# So: off, exposed as a field, and skipped below MODALITY_MIN_STEPS even when
# asked for, since that is the one thing measurement DID settle.
AUDIO_MODALITY = 1.0

# Under this many steps the modality pass is skipped whatever it is set to.
# Below it the term is the difference between a quiet track and a dead one.
MODALITY_MIN_STEPS = 25

# The distilled fast path: a step count this low is a REQUEST for it.
#
# LTX-2.3 ships a distilled variant as a LoRA over the full model: 8 steps,
# CFG 1 — no second forward pass — on its own trained sigma schedule. That is
# an order of magnitude less compute than 40 steps of double-batch CFG, and it
# is the recipe this family's community merges are tuned around. A dev-style
# schedule at 10 steps produces mush anyway, so a low step count can only MEAN
# "fast": asking for it switches the recipe rather than under-running the slow
# one.
#
# The sigmas come from diffusers' own `pipelines.ltx2.utils`, published by
# Lightricks; linspace sigmas on the distilled weights quietly cost quality.
# At CFG 1 there is no unconditional prediction, so negative prompts are
# inert on this path — quality mode (steps above the threshold) keeps them.
DISTILL_MAX_STEPS = 12
# Where aipro keeps this engine's caches, and the user's LoRAs.
HOME = os.environ.get("AIPRO_MEDIA_HOME") or os.path.expanduser("~/.aipro/engines/media")
LORAS = os.environ.get("AIPRO_LORAS") or os.path.expanduser("~/.aipro/models/loras")
DISTILL_LORA = os.path.join(LORAS, "ltx-2.3-22b-distilled-lora-384-1.1.safetensors")


def distill_plan(steps: int, loras: list | None = None) -> dict[str, Any] | None:
    """The fast-path decision, made once, engine-side, before the load.

    Returns the LoRA to add and the step count to run, or None for the
    dev-style schedule. Decided from the requested steps because that is the
    one dial the user already has; the LoRA rides the load so pipeline
    residency keys on it like any other adapter.
    """
    if steps > DISTILL_MAX_STEPS or os.environ.get("AIPRO_MEDIA_LTX2_NO_DISTILL") == "1":
        return None
    if not os.path.exists(DISTILL_LORA):
        return None
    # A distill adapter the user stacked themselves wins over this one.
    if any("distill" in str(l.get("path", "")).lower() for l in (loras or [])):
        return None
    from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES  # noqa: PLC0415

    return {
        "lora": {"path": DISTILL_LORA, "strength": 1.0},
        "steps": len(DISTILLED_SIGMA_VALUES),
        "sigmas": list(DISTILLED_SIGMA_VALUES),
        "note": (
            f"{steps} steps asked — taking the distilled fast path: "
            f"{len(DISTILLED_SIGMA_VALUES)} steps, CFG off, the published "
            "schedule. Negative prompts are inert here; steps above "
            f"{DISTILL_MAX_STEPS} run the full dev recipe."
        ),
    }

# What is actually taken FROM the checkpoint, and the prefix it lives under.
# `model.diffusion_model` is ComfyUI's name for the denoiser.
# Only the denoiser: a merge retrains that and copies everything else from the
# reference release, and the copies it carries are laid out for ComfyUI rather
# than for diffusers — see the VAE note in `_assemble`.
_FROM_FILE = {
    "transformer": "model.diffusion_model.",
}

# Taken from the reference repo even though the checkpoint also contains them.
# They are identical across every merge of a revision, the reference copies are
# small, and — the deciding reason — `AutoencoderKLLTX2Audio` has no
# `from_single_file` at all, so extracting it would mean hand-rolling a loader
# for a 110 MB model that is one download away.
_FROM_REPO = (
    "text_encoder",
    "tokenizer",
    "connectors",
    "scheduler",
    "processor",
    "audio_vae",
    "vocoder",
    "vae",
)


# The audio half of the transformer, restored from the reference release.
#
# Community LTX-2 checkpoints are merges: a base plus LoRAs trained on
# pictures. A LoRA with no audio in its training data still carries deltas for
# the audio blocks — rank-decomposed noise, since nothing ever constrained
# those directions — and baking it in scribbles over the audio attention and
# the audio-video coupling. Measured on this one: audio tensors moved 4-18%
# in relative norm from the official weights, as much as the video tensors
# the merge actually intended to change, worst in the mid blocks where sound
# is coordinated with the picture. The symptom is exactly what was chased for
# twenty runs: harsh broadband noise, a voice surfacing on a lucky seed and
# drowning on the next.
#
# So the audio half is not the merge's to keep. Every tensor on the audio
# side — audio self-attention, both cross-modal attentions, their gates and
# modulation tables — is restored from the official transformer at load time,
# leaving the video half exactly as the merge made it. This is the permanent
# form of the community workaround of muting a LoRA's audio blocks.
#
# The official tensors live in one 11.7 GB file fetched once from the same
# repo the vocoder and connectors come from. In-memory overlay rather than a
# baked cache: the prebuilt directory stays a faithful unpack of the user's
# file, and `AIPRO_MEDIA_LTX2_MERGE_AUDIO=1` turns the restore off for A/B listening.
OFFICIAL_AUDIO = os.path.join(HOME, "cache", "ltx2", "ltx23-audio-official.safetensors")

# One pattern decides which side of the model a tensor is on. `audio` catches
# the self-attention, feed-forward and modulation tables; `a2v`/`v2a`/
# `av_cross` catch the coupling in BOTH directions including the tables the
# VIDEO stream uses to modulate its half of the cross-attention — coupling
# weights are pairs, and restoring one end of a pair is worse than neither.
def is_audio_key(key: str) -> bool:
    return any(m in key for m in ("audio", "a2v", "v2a", "av_cross"))


def restore_audio_half(model, log: Callable[[str], None]) -> int:
    """Overlay the official audio tensors onto a merged transformer, in place.

    Returns how many tensors were restored. Shape-guarded per tensor, so a
    checkpoint of a different LTX-2 revision skips cleanly instead of dying —
    and a fully official checkpoint is overlaid with itself, harmlessly.
    """
    if os.environ.get("AIPRO_MEDIA_LTX2_MERGE_AUDIO") == "1":
        log("keeping the merge's own audio weights (AIPRO_MEDIA_LTX2_MERGE_AUDIO=1)")
        return 0
    if not os.path.exists(OFFICIAL_AUDIO):
        log(
            "the merge's audio weights are UNRESTORED — the official audio "
            f"half is not at {OFFICIAL_AUDIO}. Image-trained merges carry "
            "damaged audio blocks; expect noise instead of sound."
        )
        return 0
    from safetensors import safe_open  # noqa: PLC0415

    sd = model.state_dict()
    applied = skipped = 0
    with safe_open(OFFICIAL_AUDIO, framework="pt", device="cpu") as f:
        for key in f.keys():
            # The file is expected to hold only the audio half, but the video
            # half is the user's choice of checkpoint — never overwritable by
            # whatever a file on disk happens to contain.
            if not is_audio_key(key):
                skipped += 1
                continue
            target = sd.get(key)
            if target is None:
                continue
            source = f.get_tensor(key)
            if tuple(target.shape) != tuple(source.shape):
                skipped += 1
                continue
            target.copy_(source.to(target.dtype))
            applied += 1
    if skipped:
        log(f"audio restore skipped {skipped} tensors of a different shape")
    log(
        f"restored the official audio half — {applied} tensors; the video "
        "half stays the merge's"
    )
    return applied


def quantize_float8(
    model, log: Callable[[str], None], what: str = "transformer",
    force: bool = False,
) -> None:
    """Halve a module's resident size, in place, on whatever device it is on.

    Env-gated unless the caller has already decided (`force=True`, from
    `fp8_plan`). The old blanket "float8 made the frames blank" story turned
    out to be about PLACEMENT, not precision: accelerate's offload hooks do
    `.data` surgery on parameters, which flattens a torchao tensor subclass
    into garbage — so a float8 model that streams or offloads renders noise.
    Quantised and left RESIDENT on a card, it is simply the model at the
    precision its checkpoint was published at. The rule everywhere else in
    this file: float8 may exist only where it will never be moved by a hook.

    A failure to quantise is reported rather than silent: the difference
    between float8 and bfloat16 decides whether a model fits, and finding that
    out as an out-of-memory kill tells nobody anything.
    """
    if not force and os.environ.get("AIPRO_MEDIA_LTX2_FP8") != "1":
        log(f"{what} kept in bfloat16 — float8 only pays when it fits resident")
        return
    try:
        from torchao.quantization import (  # noqa: PLC0415
            Float8DynamicActivationFloat8WeightConfig,
            PerRow,
            quantize_,
        )

        quantize_(model, Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()))
        # The flag placement decisions key on: a module carrying it must be
        # placed with a plain `.to` and never handed to an offload hook.
        model._aipro_fp8 = True
        log(f"{what} quantised to float8 — about half the resident size")
    except Exception as exc:
        log(f"float8 unavailable ({type(exc).__name__}: {exc}); staying bfloat16")


def fp8_plan(model, log: Callable[[str], None], allow: bool = True) -> bool:
    """Whether the transformer should become float8 — decided now, applied by
    the ENGINE after any LoRAs are fused, so adapters quantise with the model.

    The decision is a fit question, answered with the engine's own allowances:
    float8 pays exactly when bfloat16 streams but float8 sits resident on one
    card. Everywhere else it is the wrong trade — a model that fits in bf16
    gains nothing, and a model too big even in float8 must stream, which
    float8 cannot survive (see `quantize_float8`). Two cards are required
    because the resident denoiser needs the OTHER card for the encoder and
    VAEs to visit; on one card they would land on top of it.
    """
    env = os.environ.get("AIPRO_MEDIA_LTX2_FP8")
    if env == "0":
        log("transformer stays bfloat16 (AIPRO_MEDIA_LTX2_FP8=0)")
        return False
    if not allow:
        log("transformer stays bfloat16 — a forced placement is in charge")
        return False
    if env == "1":
        log("float8 forced on (AIPRO_MEDIA_LTX2_FP8=1)")
        return True
    try:
        import torch  # noqa: PLC0415

        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            return False
    except Exception:
        return False
    size = _module_bytes(model)
    room = _max_usable_vram() - _activation_margin()
    if room <= 0 or size <= 0:
        return False
    if size <= room:
        log(f"transformer fits a card in bfloat16 ({size / 1e9:.1f} GB) — "
            "no quantisation needed")
        return False
    if size / 2 + 1e9 > room:
        log("even float8 would not fit a card whole — staying bfloat16")
        return False
    log(
        f"transformer is {size / 1e9:.1f} GB against a {room / 1e9:.1f} GB "
        "card allowance — float8 will halve it and retire the layer-by-layer "
        "streaming that costs most of every step"
    )
    return True


def _max_usable_vram() -> int:
    """The roomiest card's allowance, by the ENGINE's rule (display reserve,
    stated budgets) when it is running, raw free memory when it is not."""
    import sys  # noqa: PLC0415

    try:
        import torch  # noqa: PLC0415

        if not torch.cuda.is_available():
            return 0
        count = torch.cuda.device_count()
        for name in ("engine", "__main__"):
            fn = getattr(sys.modules.get(name), "_usable_free", None)
            if callable(fn):
                return max((int(fn(torch, i)) for i in range(count)), default=0)
        return max(
            (int(torch.cuda.mem_get_info(i)[0]) for i in range(count)), default=0
        )
    except Exception:
        return 0


def _activation_margin() -> int:
    """What a video pass needs alongside resident weights — the engine's own
    reserve where available, a conservative stand-in for tests."""
    import sys  # noqa: PLC0415

    for name in ("engine", "__main__"):
        value = getattr(sys.modules.get(name), "ACTIVATION_RESERVE_VIDEO", None)
        if isinstance(value, (int, float)) and value > 0:
            return int(value)
    return 4 * 1024**3


def _no_kv_cache(model) -> None:
    """Stop a prompt encoder allocating a cache nothing will read.

    A decoder's key-value cache is an optimisation for generating token N+1
    from token N. Used as an encoder — one pass, hidden states out, no
    continuation — every byte of it is written once and dropped, during the
    forward pass that is already the memory peak of the run.

    Set on the config rather than passed at the call site because the call is
    inside diffusers' pipeline (`output_hidden_states=True`, no `use_cache`
    argument), which falls back to exactly this.
    """
    try:
        model.config.use_cache = False
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.use_cache = False
    except Exception:
        pass


def gguf_identity(path: str) -> str:
    """Which GGUF this is, cheaply: resolved path, size and mtime — never a
    hash of gigabytes. "" when there is no file to name."""
    try:
        st = os.stat(path)
    except OSError:
        return ""
    return f"{os.path.realpath(path)}|{st.st_size}|{int(st.st_mtime)}"


def load_gemma_gguf(path: str, config_repo: str, dtype: Any, log, cache: str = ""):
    """LTX-2's prompt encoder, read from a GGUF the user already has.

    Why a GGUF at all: the official copy is Gemma 3 12B stored in float32 —
    49 GB for weights that a Q8_0 quantisation reproduces in ~13 GB with a
    perplexity difference under a tenth of a percent. Anyone running local
    models has one already, and downloading a fourth copy of Gemma to read a
    prompt is not a reasonable thing to ask.

    Why Q8_0 and not smaller: LTX-2 does not take the last hidden layer the
    way most models take T5's. It stacks ALL of them — every one of Gemma's 49
    representations is conditioning signal — so quantisation error never gets
    the chance to wash out at an output layer. Q8_0 is well inside tolerance;
    4-bit is a gamble and 2-bit is not worth trying.

    transformers dequantises the GGUF as it loads, so this costs no accuracy
    beyond the quantisation already in the file, and buys no VRAM — that comes
    from the float8 pass below.

    One more thing is switched off here: the KEY-VALUE CACHE. Gemma is a
    decoder, so transformers allocates one by default — and a decoder's cache
    exists to make the SECOND token cheap. This model is asked for exactly one
    forward pass over the prompt, its hidden states are taken, and it is never
    asked to continue. The cache is filled and thrown away: 0.2 GB on a
    512-token prompt, 0.8 GB on a 2048-token one, on the card, during the pass
    that is already the memory peak. Quantising it would halve that; not
    allocating it saves all of it, and costs nothing that is ever read.
    """
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    if not path:
        raise RuntimeError(
            "LTX-2 reads its prompt with Gemma 3 12B. Set the path to a "
            "gemma-3-12b-it Q8_0 .gguf on the model row — it is the one part "
            "no checkpoint contains and the app does not download."
        )
    if not os.path.exists(path):
        raise RuntimeError(f"no Gemma GGUF at {path}")

    # Cached like the transformer, and for the same reason: dequantising 626
    # GGUF tensors is a minute of CPU that produces the same bytes every time.
    # Keyed by the GGUF as well as the checkpoint: a different quantisation
    # of Gemma is a different encoder, and reusing the old unpack would keep
    # answering with the file the user just replaced.
    identity = gguf_identity(path)
    tag = hashlib.sha256(identity.encode()).hexdigest()[:12]
    cached = os.path.join(cache, f"text_encoder-{tag}") if cache else ""
    if cached and os.path.exists(os.path.join(cached, "config.json")):
        try:
            log("reusing the prebuilt prompt encoder")
            model = AutoModelForCausalLM.from_pretrained(cached, dtype=dtype)
            _no_kv_cache(model)
            quantize_float8(model, log, "prompt encoder")
            model._aipro_gguf = identity
            return model
        except Exception as exc:
            log(f"prebuilt encoder unusable ({type(exc).__name__}); rebuilding")

    log(f"reading the prompt encoder from {os.path.basename(path)}")
    # transformers 5 keeps GGUF blocks PACKED when it can fetch a matmul
    # kernel and unpacks only as a fallback — so, left to itself, the encoder
    # this builds depends on the network. Everything downstream (the float8
    # pass, the size plan, the cache) assumes a dense bf16 model: ask for it.
    extra: dict[str, Any] = {}
    try:
        from transformers import GgufConfig  # noqa: PLC0415

        extra["quantization_config"] = GgufConfig(dequantize=True)
    except ImportError:  # transformers 4 always unpacked
        pass
    model = AutoModelForCausalLM.from_pretrained(
        os.path.dirname(path) or ".",
        gguf_file=os.path.basename(path),
        dtype=dtype,
        **extra,
    )
    # Dense now, but still flagged as GGUF — and a GGUF model refuses
    # `save_pretrained`. Drop the flag so the unpack can be cached.
    model.hf_quantizer = None
    if hasattr(model.config, "quantization_config"):
        del model.config.quantization_config
    _no_kv_cache(model)
    if cached:
        # Written aside and renamed in: `config.json` lands first, so a save
        # cut short in place would pass the existence check above. Older
        # unpacks (another GGUF, or the pre-key `text_encoder`) are ~22 GB
        # each and unreachable once this one exists — dropped.
        partial = f"{cached}.partial"
        try:
            shutil.rmtree(partial, ignore_errors=True)
            model.save_pretrained(partial)
            shutil.rmtree(cached, ignore_errors=True)
            os.replace(partial, cached)
            for name in os.listdir(cache):
                if name.startswith("text_encoder") and name != os.path.basename(cached):
                    shutil.rmtree(os.path.join(cache, name), ignore_errors=True)
            log("prompt encoder cached — the next load skips the GGUF unpack")
        except Exception as exc:
            shutil.rmtree(partial, ignore_errors=True)
            log(f"could not cache the prompt encoder ({type(exc).__name__}: {exc})")
    quantize_float8(model, log, "prompt encoder")
    model._aipro_gguf = identity
    return model


def infer_transformer_config(part: dict) -> dict:
    """Config fields the weights disagree with the reference repo about.

    The reference config in `Lightricks/LTX-2` describes the 19B model. The
    checkpoints people merge are often a different LTX-2 revision — the 22B
    2.3, say — and two of its flags change tensor SHAPES rather than just
    behaviour. Building against the wrong ones fails at load with

        expected shape torch.Size([6, 2048]), but got torch.Size([9, 2048])

    which is diffusers correctly refusing to pour one model into another.
    Both flags are legible in the weights themselves: the modulation table has
    9 rows when the cross-attention is modulated and 6 when it is not. So they
    are read from the checkpoint rather than assumed, and any LTX-2 revision
    with the same components loads without needing a config of its own.
    """
    out: dict[str, Any] = {}

    def rows(key: str) -> int:
        t = part.get(key)
        return int(tuple(t.shape)[0]) if t is not None else 0

    video = rows("transformer_blocks.0.scale_shift_table")
    audio = rows("transformer_blocks.0.audio_scale_shift_table")
    if video:
        out["cross_attn_mod"] = video == 9
    if audio:
        out["audio_cross_attn_mod"] = audio == 9
    # Depth is a count, not a flag: a merge of a different depth would
    # otherwise build a config's worth of layers and drop the rest.
    depth = 0
    for key in part:
        head = key.split(".")
        if len(head) > 2 and head[0] == "transformer_blocks" and head[1].isdigit():
            depth = max(depth, int(head[1]) + 1)
    if depth:
        out["num_layers"] = depth
    return out


def _split(state: dict, prefix: str) -> dict:
    """The tensors under one prefix, with the prefix removed."""
    n = len(prefix)
    return {k[n:]: v for k, v in state.items() if k.startswith(prefix)}


def dequantize_comfy_fp8(
    state: dict, metadata: dict, log: Callable[[str], None]
) -> dict:
    """Undo ComfyUI's scaled-float8 packing, in place.

    Each quantised layer is three tensors: `w` in float8_e4m3, `w_scale` as the
    per-tensor factor it was divided by, and `comfy_quant` as a marker. The
    real weight is `w * w_scale` — so this multiplies it back out in bfloat16
    and drops the two bookkeeping tensors, leaving a state dict that looks like
    an ordinary checkpoint.

    A layer whose scale is missing is left exactly as it is rather than
    guessed at: a wrong scale is a silently wrong model, and the load failing
    loudly is better than a render that looks subtly incorrect.
    """
    import torch  # noqa: PLC0415

    raw = metadata.get("_quantization_metadata")
    if not raw:
        return state
    try:
        layers = json.loads(raw).get("layers", {})
    except (ValueError, AttributeError):
        return state
    if not layers:
        return state

    done = 0
    for layer in layers:
        w, s = f"{layer}.weight", f"{layer}.weight_scale"
        if w in state and s in state:
            state[w] = (state[w].to(torch.float32) * state[s].to(torch.float32)).to(
                torch.bfloat16
            )
            state.pop(s, None)
            done += 1
        state.pop(f"{layer}.comfy_quant", None)
    log(f"dequantised {done} float8 layers packed by ComfyUI")

    # Any stragglers the metadata did not list — the markers are never weights.
    for k in [k for k in state if k.endswith((".weight_scale", ".comfy_quant"))]:
        state.pop(k, None)
    return state


def _cache_dir(single_file: str, config_repo: str) -> str:
    """Where the already-unpacked model lives, keyed to what produced it.

    The unpack is deterministic: the same checkpoint, the same reference
    configs and the same dtype give byte-identical modules every time. Doing
    it on every render — read 29 GB, undo ComfyUI's float8, rebuild a 22B
    transformer, re-quantise — is three to five minutes spent recomputing a
    constant, and the OOM retry ladder pays it again per rung.

    The key covers everything that could change the answer: the file's
    identity and size, its mtime, and the configs it was built against. Change
    any of them and this is a different directory, so a stale cache cannot be
    silently reused.
    """
    st = os.stat(single_file)
    key = f"{os.path.realpath(single_file)}|{st.st_size}|{int(st.st_mtime)}|{config_repo}|v1"
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    return os.path.join(
        LTX2_CACHE,
        f"{os.path.basename(single_file).removesuffix('.safetensors')}-{digest}",
    )


_CACHE_READY = ".aipro-prebuilt"

# Every cache directory is keyed to the checkpoint's size and mtime, so a
# replaced or deleted checkpoint strands its unpack (58 GB) and its float8
# copies (19 GB each) under a name nothing will ever compute again. The
# stamp records what a directory was built from; the sweep drops any whose
# source is gone or changed. Unstamped directories are left alone — they
# are either not caches (`prompts`) or predate the stamp.
_CACHE_SOURCE = ".aipro-source"
LTX2_CACHE = os.path.join(HOME, "cache", "ltx2")


def _identity(single_file: str) -> dict[str, Any]:
    st = os.stat(single_file)
    return {"path": os.path.realpath(single_file), "size": st.st_size,
            "mtime": int(st.st_mtime)}


def _stamp_source(cache: str, single_file: str) -> None:
    """Record what `cache` was built from. Best-effort, idempotent."""
    try:
        with open(os.path.join(cache, _CACHE_SOURCE), "w") as f:
            json.dump(_identity(single_file), f)
    except OSError:
        pass


def _is_orphan(cache: str) -> bool:
    """True only for a stamped directory whose checkpoint is gone or changed."""
    try:
        with open(os.path.join(cache, _CACHE_SOURCE)) as f:
            stamp = json.load(f)
    except (OSError, ValueError):
        return False
    try:
        return _identity(stamp["path"]) != stamp
    except FileNotFoundError:
        return True
    except (OSError, KeyError, TypeError):
        return False


def sweep_orphan_caches(log: Callable[[str], None]) -> None:
    """Delete unpacks and float8 copies whose checkpoint no longer exists as
    they were built from. Never raises: a sweep is not a reason to fail."""
    for base in (LTX2_CACHE, os.path.join(LTX2_CACHE, "fp8")):
        try:
            names = os.listdir(base)
        except OSError:
            continue
        for name in names:
            path = os.path.join(base, name)
            if os.path.isdir(path) and _is_orphan(path):
                shutil.rmtree(path, ignore_errors=True)
                log(f"removed stale cache {name} — its checkpoint changed or is gone")


def _load_prebuilt(cache: str, dtype, log):
    """What a previous unpack produced, or None — the mirror of `_save_prebuilt`,
    and it reads the same `_FROM_FILE` so the two cannot drift apart again."""
    if not os.path.exists(os.path.join(cache, _CACHE_READY)):
        return None
    from diffusers import LTX2VideoTransformer3DModel  # noqa: PLC0415

    classes = {"transformer": LTX2VideoTransformer3DModel}
    try:
        log(f"reusing the prebuilt model in {os.path.basename(cache)}")
        return {
            name: classes[name].from_pretrained(
                cache, subfolder=name, torch_dtype=dtype
            )
            for name in _FROM_FILE
        }
    except Exception as exc:
        log(f"prebuilt model unusable ({type(exc).__name__}: {exc}); rebuilding")
        return None


def _save_prebuilt(cache: str, built: dict, log) -> None:
    """Write the unpacked modules so the next load skips all of this.

    Best-effort: a cache that cannot be written is a slow start, not a failed
    render, so nothing here is allowed to end a run. The ready-marker is
    written LAST, so an interrupted save leaves a directory that reads as
    absent rather than as a complete model with pieces missing.
    """
    try:
        os.makedirs(cache, exist_ok=True)
        # A rebuild after an unusable prebuilt overwrites in place, under a
        # marker that still says "complete" — interrupted there, the next load
        # would trust half-written files. Withdraw the claim first.
        ready = os.path.join(cache, _CACHE_READY)
        if os.path.exists(ready):
            os.unlink(ready)
        # Whatever came out of the checkpoint, which is the only thing the
        # unpack is expensive for. Naming the components here instead of
        # reading `_FROM_FILE` is how this broke: the VAE moved to the
        # reference repo, the tuple still said "vae", and every save died on
        # `KeyError: 'vae'` — silently, because saving is best-effort, so the
        # cache was never written and each run paid the full rebuild again.
        for name in _FROM_FILE:
            built[name].save_pretrained(os.path.join(cache, name))
        with open(os.path.join(cache, _CACHE_READY), "w") as f:
            f.write("1")
        log(f"prebuilt model saved — the next load skips the unpack")
    except Exception as exc:
        log(f"could not save the prebuilt model ({type(exc).__name__}: {exc})")


def available_ram() -> int:
    """System RAM this build may plan against, the workstation's reserve
    already taken off.

    The rule lives in the engine, next to the VRAM reserve it belongs with, and
    is reached through `sys.modules` rather than imported: the engine runs as
    `__main__`, so `import engine` would not find the running module — it
    would execute a SECOND copy of it, top-level code and all. The fallback is
    for tests, which import this adapter on its own.
    """
    import sys  # noqa: PLC0415

    for name in ("engine", "__main__"):
        fn = getattr(sys.modules.get(name), "_usable_ram", None)
        if callable(fn):
            return int(fn())
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return max(0, int(line.split()[1]) * 1024 - 16 * 1024**3)
    except OSError:
        pass
    return 0


def _require_ram_for_build(single_file: str, log: Callable[[str], None]) -> None:
    """Refuse a cold build that would take the workstation down with it.

    The unpack holds the checkpoint's tensors, their dequantised bf16 forms at
    twice the width, and the copy diffusers' converter makes — so it needs a
    multiple of the file, not the file. Once, with the cache cleared and other
    work already running, that reached 141 GB and the OOM killer chose this
    process; a machine that freezes is a worse outcome than a model that says
    it cannot start right now, so this checks first and says so.

    Only the cold path is guarded. Loading a prebuilt cache is memory-mapped
    and cheap, which is the whole reason the cache exists.
    """
    try:
        need = int(os.path.getsize(single_file) * 3.5)
    except OSError:
        return
    have = available_ram()
    if have <= 0 or have >= need:
        return
    raise MemoryError(
        f"unpacking this checkpoint for the first time needs about "
        f"{need / 1e9:.0f} GB of free RAM and only {have / 1e9:.0f} GB is "
        f"available. It is built once and cached, so this is a one-time cost "
        f"— close what you can spare and start it again. Forcing it now would "
        f"take the whole machine down, not just this render."
    )


# The fused-and-quantised transformer, saved once and reloaded in seconds.
#
# Getting from the checkpoint to a render-ready float8 denoiser costs three
# stages every time — the audio graft, the LoRA fuse, the quantise — and the
# last alone is 30-70 s of CPU. All three are deterministic in the checkpoint,
# the graft file, the adapter set and the torchao version, so their result is
# a constant, and recomputing a constant on every fast/quality switch is the
# same mistake the prebuilt cache already fixed once. safetensors cannot hold
# a torchao tensor subclass, so these are torch.save pickles — loaded with
# `weights_only=False`, which is safe here because every file in this
# directory was written by this process.
QUANT_READY = ".aipro-fp8"
QUANT_KEEP = 2  # fast + quality; a third mode evicts the stalest


def _quant_cache_dir(single_file: str, config_repo: str, sig: str) -> str:
    st = os.stat(single_file)
    graft = "no-graft"
    if os.path.exists(OFFICIAL_AUDIO):
        g = os.stat(OFFICIAL_AUDIO)
        graft = f"{g.st_size}|{int(g.st_mtime)}"
    try:
        import torchao  # noqa: PLC0415

        tao = torchao.__version__
    except Exception:
        tao = "none"
    key = (
        f"{os.path.realpath(single_file)}|{st.st_size}|{int(st.st_mtime)}|"
        f"{config_repo}|{sig}|{graft}|{tao}|fp8v1"
    )
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    return os.path.join(
        os.path.join(LTX2_CACHE, "fp8"),
        f"{os.path.basename(single_file).removesuffix('.safetensors')}-{digest}",
    )


def load_quantized_state(
    transformer, single_file: str, config_repo: str, sig: str, log
) -> bool:
    """Swap a prebuilt bfloat16 transformer's weights for the cached float8
    ones — graft, adapters and quantisation already baked in. True on hit."""
    import torch  # noqa: PLC0415

    qdir = _quant_cache_dir(single_file, config_repo, sig)
    if not os.path.exists(os.path.join(qdir, QUANT_READY)):
        return False
    try:
        log(f"reusing the quantised transformer in {os.path.basename(qdir)}")
        state = torch.load(
            os.path.join(qdir, "state.pt"), map_location="cpu",
            weights_only=False,
        )
        # `assign` swaps the tensors wholesale, which is the only correct way
        # to install a tensor subclass — `copy_` would write float8 bytes
        # into bfloat16 storage.
        transformer.load_state_dict(state, assign=True)
        transformer._aipro_fp8 = True
        transformer._aipro_fp8_baked = True
        _stamp_source(qdir, single_file)
        return True
    except Exception as exc:
        log(f"quantised cache unusable ({type(exc).__name__}: {exc}); rebuilding")
        return False


def save_quantized(
    transformer, single_file: str, config_repo: str, sig: str, log
) -> None:
    """Write the quantised transformer for the next load. Best-effort: a cache
    that cannot be written is a slower switch, never a failed render."""
    import torch  # noqa: PLC0415

    try:
        qdir = _quant_cache_dir(single_file, config_repo, sig)
        os.makedirs(qdir, exist_ok=True)
        tmp = os.path.join(qdir, "state.pt.part")
        torch.save(transformer.state_dict(), tmp)
        os.replace(tmp, os.path.join(qdir, "state.pt"))
        with open(os.path.join(qdir, QUANT_READY), "w") as f:
            f.write("1")
        _stamp_source(qdir, single_file)
        log("quantised transformer cached — the next mode switch skips the "
            "graft, the fuse and the quantise")
        base = os.path.dirname(qdir)
        entries = sorted(
            (os.path.join(base, n) for n in os.listdir(base)),
            key=os.path.getmtime,
            reverse=True,
        )
        for stale in entries[QUANT_KEEP:]:

            shutil.rmtree(stale, ignore_errors=True)
    except Exception as exc:
        log(f"could not cache the quantised transformer "
            f"({type(exc).__name__}: {exc})")


def load_ltx2(
    single_file: str,
    config_repo: str,
    job: str,
    log: Callable[[str], None],
    dtype: Any = None,
    gemma_gguf: str = "",
    allow_fp8: bool = True,
    quant_sig: str = "",
):
    """Build an `LTX2ImageToVideoPipeline` from one ComfyUI-packaged file.

    Each component is built from the slice of the state dict that belongs to
    it, against the config of the matching subfolder in the reference repo —
    which is what tells diffusers the block count and dimensions the weights
    are shaped for, and is why a merge of a different size still loads.
    """
    import torch  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415
    from diffusers import (  # noqa: PLC0415
        AutoencoderKLLTX2Video,
        LTX2ImageToVideoPipeline,
        LTX2VideoTransformer3DModel,
    )

    dtype = dtype or torch.bfloat16

    # The expensive half of this function is deterministic, so it runs once.
    # A previous unpack is loaded straight from disk — memory-mapped, already
    # converted, already the right shape — which turns three to five minutes
    # into seconds and makes an OOM retry cheap instead of punishing.
    cache = _cache_dir(single_file, config_repo)
    sweep_orphan_caches(log)
    if os.path.isdir(cache):
        _stamp_source(cache, single_file)  # adopt an unpack from before stamps
    built: dict[str, Any] = {}
    prebuilt = _load_prebuilt(cache, dtype, log)
    if prebuilt:
        built.update(prebuilt)
        # The quantised cache carries the graft, the adapters and the float8
        # conversion already baked in — on a hit all three stages are skipped.
        # Not gated on `quant_sig`: an adapter-free build is saved under the
        # empty signature (see the engine's `save_quantized` call), so gating
        # the read on it made that entry write-only — 19 GB written per load,
        # never reused, evicting entries that were. AIPRO_MEDIA_LTX2_FP8=0 must beat
        # a cache hit too, or "skips float8 for good" is not true.
        if not (allow_fp8 and os.environ.get("AIPRO_MEDIA_LTX2_FP8") != "0"
                and load_quantized_state(
            built["transformer"], single_file, config_repo, quant_sig, log
        )):
            restore_audio_half(built["transformer"], log)
            # Decided here, applied by the engine AFTER LoRAs are fused — an
            # adapter loaded onto already-quantised weights is the fragile
            # order.
            built["transformer"]._aipro_fp8_plan = fp8_plan(
                built["transformer"], log, allow_fp8
            )
        return _assemble(pipe_parts=built, config_repo=config_repo,
                         dtype=dtype, gemma_gguf=gemma_gguf, log=log, cache=cache)

    _require_ram_for_build(single_file, log)

    log(f"reading {os.path.basename(single_file)}")
    state: dict[str, Any] = {}
    with safe_open(single_file, framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        for key in f.keys():
            # Only the transformer is still taken from the checkpoint, so only
            # its tensors are materialised. The file also carries a video VAE,
            # an audio VAE and a vocoder — reading those meant holding several
            # GB that nothing would ask for, and then paying again to
            # dequantise them. This build peaked near 140 GB of RAM and the
            # kernel killed it; every tensor not read here is one that cannot
            # be doubled by the conversions downstream.
            #
            # Prefixes stay intact — see the note below on why slicing the
            # NAMES breaks detection. Dropping whole components does not:
            # diffusers still sees the `model.diffusion_model.` keys it looks
            # for.
            if key.startswith(tuple(_FROM_FILE.values())):
                state[key] = f.get_tensor(key)

    dequantize_comfy_fp8(state, metadata, log)

    missing = [
        n for n, prefix in _FROM_FILE.items()
        if not any(k.startswith(prefix) for k in state)
    ]
    if missing:
        raise RuntimeError(
            f"this LTX-2 checkpoint has no {', '.join(missing)} — it is a "
            "partial file, and the pipeline needs every component"
        )

    # The WHOLE dict goes to each component, prefixes intact.
    #
    # This is not laziness about slicing — it is required. diffusers decides a
    # checkpoint is LTX-2 by looking for three specific keys, two of which
    # carry the `model.diffusion_model.` prefix. Hand it a pre-sliced,
    # prefix-stripped dict and the detection misses, no conversion runs, the
    # ComfyUI names go into the model unrenamed, and almost every parameter is
    # left unmaterialised — surfacing much later and much less helpfully as
    # "Cannot copy out of meta tensor; no data!".
    #
    # Each converter pops the keys it owns, and the components own disjoint
    # prefixes, so building them in turn against the same dict also frees the
    # transformer's 25 GB before the VAEs are touched.
    overrides = infer_transformer_config(
        {k[len("model.diffusion_model."):]: v for k, v in state.items()
         if k.startswith("model.diffusion_model.")}
    )
    # The VAEs go FIRST, each from its own slice.
    #
    # Two reasons, both learned the hard way. The transformer's converter
    # rewrites the shared dict in place — it pops and renames as it goes — so
    # anything built after it finds its weights gone ("Weights for this
    # component appear to be missing"). And a slice is safe for these because
    # diffusers detects LTX-2 from ANY of three keys, one of which is the
    # VAE's own `per_channel_statistics.mean-of-means`. The transformer is the
    # one that needs the whole dict, and it is built last, when nothing else
    # needs what it consumes.
    # The VAE is NOT taken from the checkpoint.
    #
    # A merge retrains the denoiser; the VAE it carries is a copy of the
    # reference one. But its stage layout does not match the reference
    # CONFIG — diffusers built the decoder the config described and discarded
    # `up_blocks.7` and `.8`, so the last upsampler and the last residual
    # stage were silently absent. A decoder missing its final stage still
    # returns an image: structure survives, texture does not, and the result
    # looks like edge detection with the colours meaningless.
    #
    # Rather than reverse-engineer a config to fit weights that were never
    # meant to differ, the VAE comes from the reference repo, where weights
    # and config are guaranteed to agree.
    classes: dict[str, Any] = {
        "transformer": (LTX2VideoTransformer3DModel, ""),
    }
    for name, (cls, prefix) in classes.items():
        # The reference config describes ONE LTX-2 revision. Where this
        # checkpoint's tensors say otherwise, the tensors win — they are the
        # model; the config is only a description of one.
        extra = overrides if name == "transformer" else {}
        log(f"building {name}" + (f" — from the weights: {extra}" if extra else ""))
        source = state if prefix == "" else {
            k: v for k, v in state.items() if k.startswith(prefix)
        }
        built[name] = cls.from_single_file(
            source,
            config=config_repo,
            subfolder=name,
            torch_dtype=dtype,
            # Materialise on the CPU rather than through accelerate's meta
            # device. The fast path builds the module on `meta`, expects a
            # device map to fill it, and then fails with "Cannot copy out of
            # meta tensor" when one is inferred but the weights arrive by a
            # different route. There is system RAM enough to hold the model
            # while it is assembled, and it is moved to the card afterwards
            # anyway — so the fast path buys nothing here and costs the load.
            low_cpu_mem_usage=False,
            device_map=None,
            **extra,
        )
        # The transformer is the only component whose size decides whether this
        # model runs at all: 19-22B in bfloat16 is ~42 GB, which no 24 GB card
        # holds and two of them barely shard. float8 halves it back to ~21 GB —
        # the same quantisation every other model here gets, applied on the CPU
        # before anything is moved to the card, so the 42 GB peak never lands
        # in VRAM. The weights arrived as float8 in the first place, so this
        # returns them to the precision they were published at.


    # The cache is saved FIRST, so it stays a faithful unpack of the user's
    # file; the official audio half is overlaid on the loaded copy only.
    _save_prebuilt(cache, built, log)
    _stamp_source(cache, single_file)
    restore_audio_half(built["transformer"], log)
    built["transformer"]._aipro_fp8_plan = fp8_plan(built["transformer"], log, allow_fp8)
    return _assemble(pipe_parts=built, config_repo=config_repo, dtype=dtype,
                     gemma_gguf=gemma_gguf, log=log, cache=cache)


def _assemble(
    pipe_parts: dict, config_repo: str, dtype, gemma_gguf: str, log, cache: str = ""
):
    """Put the pipeline together around the two modules that came from the
    checkpoint. Everything else is small, identical across merges, and loaded
    from the reference copy on disk."""
    built = pipe_parts
    from diffusers import LTX2ImageToVideoPipeline  # noqa: PLC0415

    # The connectors, tokenizer, scheduler and vocoder come from the reference
    # copy — 3 GB, none of it substitutable. The TEXT ENCODER does not: the
    # official one is 49 GB of float32 Gemma 3, and a Q8_0 GGUF of the same
    # weights is an eighth of that, so it is supplied rather than downloaded.
    from diffusers import DiffusionPipeline  # noqa: PLC0415

    log(f"reading connectors, tokenizer and vocoder from {config_repo}")
    ref = DiffusionPipeline.from_pretrained(
        config_repo,
        torch_dtype=dtype,
        transformer=None,
        text_encoder=None,
    )
    for name in _FROM_REPO:
        built[name] = getattr(ref, name, None)
    built["text_encoder"] = load_gemma_gguf(
        gemma_gguf, config_repo, dtype, log, cache
    )

    pipe = LTX2ImageToVideoPipeline(**built)
    measure_pipe(pipe, log)
    return pipe


def measure_pipe(pipe, log: Callable[[str], None] | None = None) -> None:
    """Record what was actually built, on the pipeline, and say so.

    The generic estimator sizes a single-file checkpoint by the FILE — 29 GB
    here — and then treats that as the largest component too, because a file
    has no components to compare. Both numbers are wrong for this loader: the
    29 GB is float8 on disk and holds parts we do not take, and what has to
    fit on a card is the biggest MODULE, not the archive. Left uncorrected
    the placement drops to streaming one layer at a time from system RAM,
    which is roughly ten times slower than the PCIe hop it was avoiding.

    Called again after quantisation, because a placement decided on the
    pre-quantise numbers is a placement made on a size that stopped being true.
    """
    sizes = {name: _module_bytes(getattr(pipe, name, None)) for name in
             ("transformer", "text_encoder", "connectors", "vae", "audio_vae",
              "vocoder")}
    resident = sum(sizes.values())
    largest = max(sizes.values())
    pipe._aipro_resident = resident
    pipe._aipro_largest = largest
    if log:
        log(
            "built: " + ", ".join(
                f"{k} {v / 1e9:.1f} GB" for k, v in sizes.items() if v
            ) + f" — {resident / 1e9:.1f} GB resident, largest {largest / 1e9:.1f} GB"
        )


def _module_bytes(module) -> int:
    """Bytes a built module actually occupies, parameters and buffers.

    Asked of the model rather than of the file it came from: after float8 the
    transformer is half what its weights weighed on disk, and a placement
    decided on the disk figure is a placement made on a number that stopped
    being true two steps ago.
    """
    if module is None or not hasattr(module, "parameters"):
        return 0
    # By storage, deduplicated by address — `numel * element_size` reports a
    # torchao float8 tensor at the dtype it PRESENTS, which is bfloat16, so a
    # 21 GB quantised transformer measured as 38 GB and every placement
    # decision downstream was made against a number nearly twice the truth.
    seen: dict[int, int] = {}
    total = 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        impl = getattr(tensor, "tensor_impl", None)
        parts = [p for p in (getattr(impl, "float8_data", None),
                             getattr(impl, "scale", None)) if p is not None]
        if not parts:
            # torchao 0.15 renamed the internals: `Float8Tensor` carries its
            # real bytes as `qdata` with a `scale` beside it. Missed, a 19 GB
            # transformer reports as its 38 GB bfloat16 presentation again.
            parts = [p for p in (getattr(tensor, "qdata", None),
                                 getattr(tensor, "scale", None))
                     if p is not None]
        # A quantised tensor keeps its real bytes in the inner storages; a
        # plain one is its own. Either way, count each storage once — and fall
        # back PER TENSOR, so one tensor that refuses to be inspected costs
        # its own size in accuracy rather than the whole module's.
        if not parts:
            parts = [tensor]
        counted = False
        for part in parts:
            try:
                storage = part.untyped_storage()
                seen[storage.data_ptr()] = storage.nbytes()
                counted = True
            except Exception:
                continue
        if not counted:
            total += tensor.numel() * tensor.element_size()
    return total + sum(seen.values())


def _takes(pipe, name: str) -> bool:
    """Whether this pipeline's call accepts that argument — asked rather than
    assumed, so a diffusers version without it is skipped instead of raising."""
    try:
        import inspect  # noqa: PLC0415

        return name in inspect.signature(pipe.__call__).parameters
    except Exception:
        return False


# How many tokens one feed-forward slice carries.
#
# The transformer's GEGLU feed-forward projects every token to 8x the hidden
# width before gating, all in one allocation: tokens x 32768 halfs. At 4K
# that single tensor is gigabytes — measured on the clip that died, ~6 GB per
# block, and it was the allocation the render actually failed on — while
# carrying no information across tokens at all: a feed-forward is pointwise,
# every row independent. So it is sliced over tokens, which changes peak
# memory and nothing else; the numbers that come out are the same numbers.
#
# 8192 tokens keeps the slice near 0.8 GB — big enough that the GEMMs stay
# saturated (a 8192x4096 matmul is not a small kernel), small enough that the
# spike disappears into the budget. Clips under one slice take the untouched
# path and pay nothing.
FF_CHUNK_TOKENS = 8192


def chunk_feed_forwards(transformer, log: Callable[[str], None] | None = None) -> int:
    """Make every feed-forward in the model run over tokens in slices.

    In place and idempotent — a parked pipeline that is woken again keeps its
    wrapping and is not wrapped twice.

    Streaming placements complicate it, and the complication is handled here
    rather than ignored: accelerate's offload hooks sit on the LEAF Linears
    and reload their weights from RAM on every call, so slicing above them
    naively would turn one weight transfer into one PER SLICE — a memory fix
    traded for a transfer storm. The wrapper instead holds the hooks open
    across the loop: `pre_forward` once (weights on), `offload` flipped off
    so the per-slice calls are plain compute, then flipped back and
    `post_forward` once (weights off). That is exactly the sequence
    accelerate's own wrapper runs, at slice-loop granularity instead of
    per-call.
    """
    wrapped = 0
    for block in getattr(transformer, "transformer_blocks", None) or []:
        for name in ("ff", "audio_ff"):
            ff = getattr(block, name, None)
            if ff is None or getattr(ff, "_aipro_chunked", False):
                continue

            def sliced(x, *a, _ff=ff, _inner=ff.forward, **k):
                n = x.shape[1]
                if n <= FF_CHUNK_TOKENS:
                    return _inner(x, *a, **k)
                held = [
                    (m, m._hf_hook)
                    for m in _ff.modules()
                    if getattr(getattr(m, "_hf_hook", None), "offload", False)
                ]
                for m, h in held:
                    h.pre_forward(m)
                    h.offload = False
                try:
                    out = None
                    for i in range(0, n, FF_CHUNK_TOKENS):
                        piece = _inner(x[:, i:i + FF_CHUNK_TOKENS], *a, **k)
                        if out is None:
                            out = x.new_empty(
                                (x.shape[0], n, piece.shape[-1]),
                                dtype=piece.dtype,
                            )
                        out[:, i:i + piece.shape[1]] = piece
                    return out
                finally:
                    for m, h in held:
                        h.offload = True
                        h.post_forward(m, None)

            ff.forward = sliced
            ff._aipro_chunked = True
            wrapped += 1
    if wrapped and log:
        log(
            f"feed-forwards sliced over tokens, {FF_CHUNK_TOKENS} at a time "
            f"({wrapped} modules) — same numbers, flat memory"
        )
    return wrapped


def render_ltx2(
    pipe,
    image,
    prompt: str,
    negative: str,
    width: int,
    height: int,
    num_frames: int,
    fps: float,
    steps: int,
    guidance: float,
    seed: int,
    on_step,
    log: Callable[[str], None] | None = None,
    want_audio: bool = True,
    audio_guidance: float = 0.0,
    audio_modality: float = 0.0,
    sigmas: list | None = None,
    distilled: bool = False,
) -> tuple[list, Any, int]:
    """One pass: frames and the soundtrack that belongs to them.

    Returns `(frames, audio, sample_rate)`. `audio` is None when the build has
    no audio half — a plain video-only LTX-2 variant still renders, it just
    has nothing to mux.
    """
    import torch  # noqa: PLC0415

    # Which revision's sigma the cross-attention modulation is computed from.
    #
    # `use_cross_timestep` defaults to False, which is LTX-2.0 behaviour, and
    # it is used at every step in all three modulation paths. A 2.3 transformer
    # driven on the 2.0 sigma still denoises — the motion is coherent and the
    # colours are right — but the detail it should be resolving is modulated
    # against the wrong timestep and washes out, which looks like a painting or
    # a ghost of the video rather than the video.
    #
    # The model says which it is: 2.3 carries nine modulation rows where 2.0
    # carries six, and diffusers records that as `cross_attn_mod`. Read from
    # the built transformer rather than from the load, so a pipeline restored
    # from the prebuilt cache answers the same way.
    cfg = getattr(getattr(pipe, "transformer", None), "config", None)
    cross = bool(
        getattr(cfg, "cross_attn_mod", False)
        or getattr(cfg, "audio_cross_attn_mod", False)
    )
    # Every render, not just the big ones: small clips take the untouched
    # path inside the wrapper, and deciding here from geometry would just
    # duplicate the token count the wrapper already sees.
    if getattr(pipe, "transformer", None) is not None:
        chunk_feed_forwards(pipe.transformer, log)
    extra: dict[str, Any] = {}
    if cross and _takes(pipe, "use_cross_timestep"):
        extra["use_cross_timestep"] = True
    if log:
        log(
            "sampling on the LTX-2.3 sigma path" if extra
            else "sampling on the LTX-2.0 sigma path — this model reports no "
                 "2.3 modulation"
        )

    # The audio half wants its own, much higher, guidance.
    #
    # One `guidance_scale` drove both modalities only because the pipeline
    # falls back to it — and 4.0, which is right for the picture, leaves the
    # sound under-guided. The LTX-2.3 authors publish separate numbers for
    # exactly this (3.0 video, 7.0 audio), and the audio value costs nothing
    # extra: it is a different scale applied to the SAME conditional and
    # unconditional predictions the video CFG already computes.
    #
    # Deliberately not raised on 2.0 builds: the numbers are 2.3's, and the two
    # revisions do not share a recipe.
    if distilled:
        # The distilled recipe IS its numbers: CFG 1 on both halves — one
        # forward pass per step — on the published sigma schedule. Guidance
        # fields are ignored on this path because guiding a distilled model is
        # what fries it.
        guidance = 1.0
        audio_guidance = 1.0
    else:
        audio_guidance = float(audio_guidance or 0) or AUDIO_GUIDANCE
    if cross and _takes(pipe, "audio_guidance_scale"):
        extra["audio_guidance_scale"] = audio_guidance
    if sigmas and _takes(pipe, "sigmas"):
        extra["sigmas"] = list(sigmas)
    # CFG must push away from SOMETHING. An empty negative prompt makes the
    # unconditional "whatever the model does undirected" — for the audio half
    # that is music or noise, and guiding 6x away from it is how a track comes
    # out as loud hiss. The user's own negative always wins; this fills in only
    # when they left it blank while guidance is on.
    if not (negative or "").strip() and (guidance > 1 or audio_guidance > 1):
        negative = DEFAULT_NEGATIVE
        if log:
            log("negative prompt empty — using the LTX-2 default; CFG needs "
                "something to push away from")
    # Modality guidance when the track is being kept AND the schedule is long
    # enough to carry it. A run about to discard the sound must not pay for the
    # extra pass, and a draft-length run is made worse by it, not better.
    modality = float(audio_modality or 0) or AUDIO_MODALITY
    if want_audio and cross and modality > 1.0 and steps >= MODALITY_MIN_STEPS \
            and _takes(pipe, "audio_modality_scale"):
        extra["audio_modality_scale"] = modality
    elif want_audio and cross and modality > 1.0 and log:
        log(
            f"modality guidance off below {MODALITY_MIN_STEPS} steps — at "
            f"{steps} it empties the track rather than sharpening it"
        )
    if log and extra.get("audio_guidance_scale"):
        log(
            f"audio guidance {audio_guidance:g} against video {guidance:g}"
            + (
                f", modality guidance {modality:g} — one extra pass per step, "
                "and what makes the sound belong to this shot"
                if extra.get("audio_modality_scale") else ""
            )
        )

    # The prompt, encoded once per wording rather than once per render.
    #
    # Seed hunting is many renders of ONE prompt, and every one of them used
    # to push it through a 23 GB Gemma whose weights stream over PCIe — the
    # slowest possible way to recompute a constant. The embeddings are cached
    # on disk by wording; a repeat prompt skips the text encoder entirely.
    embeds = encode_prompt_cached(
        pipe, prompt, negative,
        cfg=(guidance > 1 or audio_guidance > 1), log=log,
    )
    out = pipe(
        image=image,
        prompt=None if embeds else prompt,
        negative_prompt=None if embeds else (negative or None),
        width=width,
        height=height,
        num_frames=num_frames,
        frame_rate=float(fps),
        num_inference_steps=steps,
        guidance_scale=float(guidance),
        generator=torch.Generator(device="cpu").manual_seed(seed),
        output_type="pil",
        callback_on_step_end=on_step,
        **(embeds or {}),
        **extra,
    )
    frames = out.frames[0] if out.frames is not None else []
    audio = getattr(out, "audio", None)
    if audio is not None and len(audio) > 0:
        audio = audio[0]
    else:
        audio = None
    return frames, audio, audio_sample_rate(pipe)


# Encoded prompts on disk. An entry is the stacked hidden states of every
# Gemma layer — ~385 MB per polarity in bf16 — so the cache is small and
# pruned, not unbounded: seed hunting uses one wording at a time.
PROMPT_CACHE = os.path.join(HOME, "cache", "ltx2", "prompts")
PROMPT_CACHE_KEEP = 4


def encode_prompt_cached(
    pipe,
    prompt: str,
    negative: str,
    cfg: bool,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any] | None:
    """The pipeline kwargs for an already-encoded prompt, or None to let the
    pipeline encode it itself.

    Best-effort by design: any failure here falls back to the ordinary path,
    because a cache must never be the reason a render fails. Keyed by the
    wording, the negative (only when CFG will read it) and the CFG shape.
    """
    import torch  # noqa: PLC0415

    if not prompt or not hasattr(pipe, "encode_prompt"):
        return None
    try:
        key = hashlib.sha256(
            # The encoder's identity is part of the answer: the same wording
            # through a different Gemma GGUF is a different embedding.
            f"v2|{getattr(pipe.text_encoder, '_aipro_gguf', '')}\x1f"
            f"{prompt}\x1f{negative if cfg else ''}\x1f{int(cfg)}".encode()
        ).hexdigest()[:24]
        path = os.path.join(PROMPT_CACHE, f"{key}.pt")
        names = (
            "prompt_embeds", "prompt_attention_mask",
            "negative_prompt_embeds", "negative_prompt_attention_mask",
        )
        if os.path.exists(path):
            saved = torch.load(path, map_location="cpu", weights_only=True)
            os.utime(path, None)  # LRU by mtime
            if log:
                log("reusing the encoded prompt — the text encoder is skipped")
        else:
            with torch.no_grad():
                encoded = pipe.encode_prompt(
                    prompt=prompt,
                    negative_prompt=(negative or "") if cfg else None,
                    do_classifier_free_guidance=cfg,
                )
            saved = {
                n: (t.detach().to("cpu") if t is not None else None)
                for n, t in zip(names, encoded)
            }
            os.makedirs(PROMPT_CACHE, exist_ok=True)
            tmp = f"{path}.part"
            torch.save(saved, tmp)
            os.replace(tmp, path)
            _prune_prompt_cache()
            if log:
                log("encoded prompt cached — repeats of this wording skip "
                    "the text encoder")
        device = getattr(pipe, "_execution_device", "cpu")
        return {
            n: (t.to(device) if t is not None else None)
            for n, t in saved.items()
        }
    except Exception as exc:
        if log:
            log(f"prompt cache unavailable ({type(exc).__name__}: {exc}) — "
                "encoding in the pipeline")
        return None


def _prune_prompt_cache() -> None:
    """Oldest entries out, newest PROMPT_CACHE_KEEP stay."""
    try:
        entries = sorted(
            (os.path.join(PROMPT_CACHE, n) for n in os.listdir(PROMPT_CACHE)
             if n.endswith(".pt")),
            key=os.path.getmtime,
            reverse=True,
        )
        for stale in entries[PROMPT_CACHE_KEEP:]:
            os.unlink(stale)
    except OSError:
        pass


def audio_sample_rate(pipe) -> int:
    """The rate the VOCODER emits at — never the audio VAE's.

    The two are different numbers on purpose and only one of them describes the
    waveform. `audio_vae.config.sample_rate` is 16 kHz, the rate its mel
    spectrograms represent; the vocoder's bandwidth-extension stage upsamples
    that to `output_sampling_rate`, 48 kHz on LTX-2.3, and the pipeline returns
    the vocoder's output untouched.

    Asking the VAE was a three-times error in the wrong direction: the file
    opened, so nothing complained, and a woman's line came out nineteen
    semitones down at a third of the pace. Hence the vocoder only — a missing
    attribute here must fall through to the documented default rather than to a
    number that happens to exist on a neighbouring component.
    """
    cfg = getattr(getattr(pipe, "vocoder", None), "config", None)
    for attr in ("output_sampling_rate", "sampling_rate", "sample_rate"):
        rate = getattr(cfg, attr, None) if cfg is not None else None
        if isinstance(rate, int) and rate > 0:
            return rate
    return 48000


# Below this, a track is not quiet — it is nothing. A vocoder handed latents it
# cannot decode emits a floor around -100 dBFS, which muxes into a perfectly
# valid, perfectly inaudible audio stream: the failure looks exactly like a file
# that has sound, right up until you press play.
#
# It must be the SAME number the mixer drops a source at. It was not: this
# rejected below -60 while the mixer dropped below -50, so a track at -53 was
# accepted here — which told the caller the model HAD produced sound, so no bed
# was dubbed — and then discarded at the mix. The clip came out with no sound at
# all and nothing in the log said which stage ate it. One threshold, checked
# once, or the two disagree exactly where it matters.
SILENCE_DBFS = -50.0

# The window the level is measured over. The SAME as `engine.LEVEL_WINDOW`,
# for the same reason the threshold is shared: two stages measuring the same
# track differently is how a track gets kept by one and dropped by the other.
LEVEL_WINDOW = 0.4


def _loudest_dbfs(mono, rate: int, window: float = LEVEL_WINDOW) -> float:
    """dBFS of the loudest `window` seconds of a mono float signal."""
    import numpy as np  # noqa: PLC0415

    n = max(1, int(window * rate))
    if mono.size < n:
        blocks = mono[None, :]
    else:
        usable = mono[: mono.size - mono.size % n]
        blocks = usable.reshape(-1, n)
    rms = float(np.sqrt(np.square(blocks, dtype="float64").mean(axis=1)).max())
    return 20.0 * math.log10(rms) if rms > 0 else -math.inf


def write_audio(
    audio,
    sample_rate: int,
    path: str,
    log: Callable[[str], None] | None = None,
) -> str | None:
    """The generated track as a WAV the muxer can take, or None if silent."""
    if audio is None:
        return None
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    a = audio.detach().to(torch.float32).cpu() if torch.is_tensor(audio) else audio
    a = np.asarray(a)
    # Vocoders emit (channels, samples); WAV wants (samples, channels).
    if a.ndim == 1:
        a = a[:, None]
    elif a.ndim == 2 and a.shape[0] <= 8 and a.shape[0] < a.shape[1]:
        a = a.T
    elif a.ndim > 2:
        a = a.reshape(a.shape[-2], a.shape[-1]).T
    peak = float(np.max(np.abs(a))) if a.size else 0.0
    # Reported every time, because the level is the one property of a generated
    # track that says whether the model produced sound or produced nothing, and
    # it is free to measure here and expensive to discover later.
    #
    # The loudest LEVEL_WINDOW, not the whole-file RMS, and the same measure
    # the mixer's gate uses — see `wav_level_dbfs`. Whole-file RMS counts the
    # pauses in a spoken line against it: a real clip scored -51.5 dBFS that
    # way and -43.0 dBFS over its loudest window, and only one of those is a
    # statement about whether the model made a sound.
    dbfs = _loudest_dbfs(a.mean(axis=1), int(sample_rate)) if a.size else -math.inf
    if log:
        log(f"the model's soundtrack: {dbfs:.0f} dBFS, peak {peak:.3f}")
    if peak == 0.0 or dbfs < SILENCE_DBFS:
        if log:
            log(
                "that is silence, not a soundtrack — the audio half did not "
                "resolve. More steps, or less audio guidance."
            )
        return None
    # Trimmed, not normalised: the model decided the level, and lifting a quiet
    # track to full scale would also lift its noise floor. The MIXER lifts it,
    # after measuring — which is exactly why what leaves here must stay float.
    a = np.clip(a, -1.0, 1.0).astype("float32")

    # FLOAT, not 16-bit PCM, and this is the whole reason the handoff exists.
    #
    # This vocoder emits quietly: peak 0.0195 measured off a real clip, which
    # is 638 of int16's 65535 codes — 10.3 of the 16 bits, and the rest of the
    # word spent on headroom nothing ever reaches. Quantising there was free
    # only if the level stayed; it does not. The mixer then applies ~31 dB of
    # gain to reach its loudness target and lifts the quantisation error with
    # the signal, so the damage is done before anything can undo it.
    #
    # Measured on a voice-like track at that exact peak, normalised after:
    #
    #     int16 truncated  41.4 dB SNR overall, 18.0 dB on the decay tail
    #     int16 rounded    46.5 dB SNR overall, 22.2 dB on the decay tail
    #     float32          exact
    #
    # The tail is the number that matters. A decay riding on one or two LSBs
    # is a staircase, not a fade, and a staircase amplified 31 dB is the
    # granular crackle heard as "creaking" — worst exactly where a voice
    # trails off, which is where an ear listens hardest.
    #
    # Nothing downstream wants integers: the mixer's filters are float, and
    # the AAC encoder at the mux is float. The 16-bit step was pure loss.
    try:
        import soundfile as sf  # noqa: PLC0415

        sf.write(path, a, int(sample_rate), subtype="FLOAT")
        return path
    except Exception:
        pass

    # Only if soundfile is missing. Rounded, never truncated — `astype` on a
    # float array truncates toward zero, an error that follows the signal
    # instead of sitting under it as noise.
    import wave  # noqa: PLC0415

    pcm = np.rint(a * 32767.0).clip(-32768, 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())
    return path

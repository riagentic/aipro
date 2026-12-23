#!/usr/bin/env python3
"""aipro media worker.

One long-lived process driven by NDJSON on stdin, answering with NDJSON on
stdout. Keeping it resident is the whole point: a loaded pipeline stays in VRAM,
so the second generation skips a 30-90 s weight load.

Protocol
--------
in   {"id": str, "op": "probe"|"tokens"|"image"|"video"|"audio"|"speech"|"unload"|"shutdown", ...}
out  {"id": str, "ev": "progress", "phase": str, "step": int, "steps": int}
     {"id": str, "ev": "log", "message": str}
     {"id": str, "ev": "done", ...op-specific payload}
     {"id": str, "ev": "error", "message": str}

Every line on stdout is a JSON object. Anything a library prints goes to stderr,
which the parent surfaces as diagnostics — stdout stays a clean channel.

AIPRO_MEDIA_FAKE=1 replaces the model calls with deterministic synthetic output. It
exercises the entire protocol, file layout and muxing path without a GPU, which
is what the test-suite runs against.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

FAKE = os.environ.get("AIPRO_MEDIA_FAKE") == "1"
# Lets a test create a job that lasts long enough to be cancelled.
FAKE_STEP_MS = float(os.environ.get("AIPRO_MEDIA_FAKE_STEP_MS", "0"))


# --------------------------------------------------------------------------
# transport


def emit(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()


# Where aipro keeps this engine's caches and log, and the user's LoRAs.
HOME = os.environ.get("AIPRO_MEDIA_HOME") or os.path.expanduser("~/.aipro/engines/media")
LORAS = os.environ.get("AIPRO_LORAS") or os.path.expanduser("~/.aipro/models/loras")
_LOG_FILE = os.path.join(HOME, "engine.log")


def log(job: str, message: str) -> None:
    emit({"id": job, "ev": "log", "message": str(message)[:400]})
    # Also to a file. Every diagnosis this session was made by inferring from
    # nvidia-smi, because the engine's own account of what it decided reached
    # the app and stopped there. A run that fails at minute four should leave
    # a record of which rung it chose and what it measured, not a number in a
    # monitoring tool that has to be guessed backwards from.
    try:
        with open(_LOG_FILE, "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} [{job}] {message}\n")
    except Exception:
        pass


# --------------------------------------------------------------------------
# lazy torch / diffusers — importing them costs seconds, so `probe` on a
# fake run and a malformed request never pay for it.


_torch = None


def torch():
    global _torch
    if _torch is None:
        import torch as t  # noqa: PLC0415

        _torch = t
    return _torch


def gpu_info() -> list[dict[str, Any]]:
    if FAKE:
        return [{"name": "fake-gpu", "memGB": 24}]
    try:
        t = torch()
        if not t.cuda.is_available():
            return []
        return [
            {
                "name": t.cuda.get_device_name(i),
                "memGB": round(t.cuda.get_device_properties(i).total_memory / 1e9),
            }
            for i in range(t.cuda.device_count())
        ]
    except Exception:
        return []


# --------------------------------------------------------------------------
# pipeline cache


@dataclass
class Loaded:
    key: str
    pipe: Any
    # Which parking slot this pipeline may wait in when another takes over —
    # "" means it is torn down instead. The still-then-clip flow alternates
    # between one image model and one video model, and rebuilding a 22B
    # pipeline because a 7 GB image model needed the worker is the single
    # biggest avoidable cost in that loop. One slot per role: the two live on
    # different cards, so a parked one costs the other nothing it measures
    # placements against — every fit decision reads free VRAM live.
    slot: str = ""


_current: Loaded | None = None

# The pipelines waiting their turn, by slot. Parked, not cached: at most one
# video and one image pipeline exist in the process, and every full unload —
# errors, the OOM ladder, the shutdown op — clears these too. Warm swaps are
# an optimisation; reclaiming memory is a guarantee.
_parked: dict[str, Loaded] = {}


def _stash_or_unload() -> None:
    """Make room for a different pipeline: park the current one if its slot
    allows, tear it down if not."""
    global _current
    if _current is None:
        return
    if _current.slot and not FAKE:
        slot = _current.slot
        previous = _parked.pop(slot, None)
        _parked[slot] = _current
        _current = None
        log("engine", f"parking the {slot} pipeline — no teardown, wakes free")
        if previous is not None:
            _release(previous.pipe)
        return
    unload()

# Pipelines whose classifier-free guidance knob is not `guidance_scale`.
_CFG_ARG = {
    "QwenImagePipeline": "true_cfg_scale",
    "QwenImage21Pipeline": "true_cfg_scale",
}

# Pipelines whose guidance is an EXTRA term rather than a blend.
#
# Z-Image computes `pred = pos + g*(pos - neg)`, where every other pipeline
# here computes `neg + g*(pos - neg)`. The two agree at `g_zimage = g - 1`,
# which is the whole of this table: the app speaks one convention — the A1111
# one, where 1 is no guidance at all — and the offset translates it. Without
# it the catalogue's 1.0 meant an effective CFG of 2.0 AND a second transformer
# pass on every step, on the default model, for a number that reads as "off".
_CFG_OFFSET = {"ZImagePipeline": 1.0}


def _prompt_notice(pipe, prompt: str) -> str:
    """What the text encoder will not see, in words the user can act on.

    Truncation is the quietest way to lose half a prompt: CLIP stops at 77
    tokens, diffusers logs a warning, and this worker sets DIFFUSERS_VERBOSITY
    to `error` so nothing ever printed it. A three-line prompt on an SDXL
    checkpoint was being cut in half in total silence, and the only visible
    symptom was a picture that ignored everything after the first sentence.

    Both limits are checked and the smaller wins: the tokenizer's own
    `model_max_length` (77 on CLIP) and the pipeline's `max_sequence_length`
    default (512 on the T5/LLM encoders), because either can be the one that
    bites first.
    """
    tok = getattr(pipe, "tokenizer", None)
    if tok is None or not prompt.strip():
        return ""
    limits = []
    own = int(getattr(tok, "model_max_length", 0) or 0)
    # Transformers uses a colossal sentinel for "no limit"; it is not one.
    if 0 < own < 100_000:
        limits.append(own)
    seq = _param_default(pipe, "max_sequence_length")
    if isinstance(seq, int) and seq > 0:
        limits.append(seq)
    if not limits:
        return ""
    limit = min(limits)
    try:
        n = len(tok(prompt, truncation=False, add_special_tokens=True).input_ids)
    except Exception:
        return ""
    if n <= limit:
        return ""
    return (
        f"the prompt is {n} tokens and this model reads {limit} — everything "
        f"after roughly the first {limit} was not used. Shorten it, or put "
        f"what matters first."
    )


def _param_default(target, name: str):
    """A pipeline call's default for one keyword, or None if it has none.

    Takes an instance or the CLASS: the class answers without loading a single
    weight, which is what lets the token counter know a model's limit while the
    user is still typing the prompt."""
    import inspect  # noqa: PLC0415

    call = target.__call__ if isinstance(target, type) else type(target).__call__
    try:
        param = inspect.signature(call).parameters.get(name)
    except (TypeError, ValueError):
        return None
    if param is None or param.default is inspect.Parameter.empty:
        return None
    return param.default

# Samplers the UI offers, as (diffusers class, extra config). Each is built
# `from_config` of the scheduler the model shipped with, so it inherits that
# model's beta schedule and prediction type — this picks the solver, not a
# different model. Only offered for the UNet architectures, where the
# scheduler is genuinely separable; see core/sampling.ts.
_SAMPLERS = {
    "euler": ("EulerDiscreteScheduler", {}),
    "euler-a": ("EulerAncestralDiscreteScheduler", {}),
    "dpmpp-2m": ("DPMSolverMultistepScheduler", {"algorithm_type": "dpmsolver++"}),
    "dpmpp-2m-karras": (
        "DPMSolverMultistepScheduler",
        {"algorithm_type": "dpmsolver++", "use_karras_sigmas": True},
    ),
    "dpmpp-sde-karras": ("DPMSolverSDEScheduler", {"use_karras_sigmas": True}),
    "unipc": ("UniPCMultistepScheduler", {}),
    "ddim": ("DDIMScheduler", {}),
    "heun": ("HeunDiscreteScheduler", {}),
    "lms": ("LMSDiscreteScheduler", {}),
}


def _accepts(pipe, name: str) -> bool:
    """Whether this pipeline's call takes that argument. Cheaper than a table
    that would go stale the next time diffusers adds a parameter."""
    try:
        import inspect  # noqa: PLC0415

        return name in inspect.signature(pipe.__call__).parameters
    except Exception:
        return False


def _apply_sampler(pipe, name: str, job: str) -> None:
    """Swap the solver, or put the model's own back.

    Pipelines are cached and reused, so a swap made for one render is still
    there for the next: the scheduler the pipeline loaded with is remembered
    the first time through and restored whenever the choice is "default".
    Without that, picking Euler once would silently apply it forever."""
    original = getattr(pipe, "_aipro_scheduler", None)
    if original is None:
        original = pipe.scheduler
        try:
            pipe._aipro_scheduler = original
        except Exception:
            return  # a pipeline that refuses attributes cannot be swapped safely
    if not name or name == "default":
        if pipe.scheduler is not original:
            log(job, "sampler: the model's own")
            pipe.scheduler = original
        return
    entry = _SAMPLERS.get(name)
    if entry is None:
        raise RuntimeError(f"unknown sampler: {name}")
    cls_name, extra = entry
    import diffusers  # noqa: PLC0415

    cls = getattr(diffusers, cls_name, None)
    if cls is None:
        raise RuntimeError(f"this diffusers build has no {cls_name}")
    log(job, f"sampler: {name} ({cls_name})")
    pipe.scheduler = cls.from_config(original.config, **extra)


_FP8_HOOKS_OK: list[Any] = [None]


def _fp8_survives_offload() -> bool:
    """Whether float8 weights stay float8 through accelerate's offload hooks.

    Asked of THIS machine, once, because the answer is a property of the
    installed torchao and accelerate — and it has changed. The hooks used to
    do `.data` surgery that shredded a torchao tensor subclass into noise,
    which is why every out-of-memory on a float8 pipeline rebuilt it in
    bfloat16. That rebuild DOUBLES the weights at the exact moment memory ran
    short, and then streams them, which is the slowest rung there is.

    Guessing is expensive in both directions: assume it works where it does
    not and every frame comes out as noise; assume it fails where it works and
    half the VRAM is wasted on every rung below resident. So it is measured —
    two small linears, one forward each, a few milliseconds, cached for the
    life of the worker.
    """
    if _FP8_HOOKS_OK[0] is not None:
        return bool(_FP8_HOOKS_OK[0])
    _FP8_HOOKS_OK[0] = False
    try:
        t = torch()
        if not t.cuda.is_available():
            return False
        import torch.nn as nn  # noqa: PLC0415

        from accelerate import cpu_offload  # noqa: PLC0415
        from torchao.quantization import (  # noqa: PLC0415
            Float8DynamicActivationFloat8WeightConfig,
            PerRow,
            quantize_,
        )

        n = 256
        t.manual_seed(0)
        x = t.randn(8, n, dtype=t.bfloat16)
        weights = nn.Sequential(
            nn.Linear(n, n, bias=False), nn.Linear(n, n, bias=False)
        ).to(t.bfloat16)

        def quantised():
            m = nn.Sequential(
                nn.Linear(n, n, bias=False), nn.Linear(n, n, bias=False)
            ).to(t.bfloat16)
            m.load_state_dict(weights.state_dict())
            quantize_(m, Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()))
            return m

        resident = quantised().to("cuda:0")(x.to("cuda:0")).float().cpu()
        offloaded = cpu_offload(
            quantised(), execution_device=t.device("cuda:0")
        )(x).float().cpu()
        drift = (offloaded - resident).norm() / max(float(resident.norm()), 1e-9)
        _FP8_HOOKS_OK[0] = bool(drift < 1e-3)
    except Exception:
        # Anything unexpected means the safe answer, which is the old one.
        _FP8_HOOKS_OK[0] = False
    log(
        "engine",
        "float8 survives offload hooks — keeping it on every placement"
        if _FP8_HOOKS_OK[0]
        else "float8 does not survive offload hooks here — bfloat16 below "
             "resident",
    )
    return bool(_FP8_HOOKS_OK[0])


def _quant_mode(requested: str) -> str:
    """Which quantisation to build.

    `AIPRO_MEDIA_QUANT=nf4|fp8w|fp8` forces one for the whole worker — the way to
    compare two arrangements on the same prompt and seed without editing code
    between the runs, and the reason it outranks everything else. Otherwise
    the caller decides: what the user picked on the model row, or what the
    engine worked out for itself.
    """
    forced = os.environ.get("AIPRO_MEDIA_QUANT", "").strip().lower()
    if forced in ("nf4", "fp8w", "fp8"):
        return forced
    return requested or "fp8"


def t_bfloat16():
    """`torch.bfloat16`, without importing torch at module scope."""
    return torch().bfloat16


def _quant_config(components: list[str], job: str, mode: str = "fp8"):
    """float8 dynamic activation/weight — the fastest thing a Blackwell card
    runs that still fits a 13 B transformer in 24 GB.

    Three details this got wrong before, each of which silently disabled
    quantisation and turned into an out-of-memory error one minute later:
      * `quant_kwargs` cannot mix a diffusers component with a transformers one
        — the two config classes have different signatures, so an explicit
        `quant_mapping` is required;
      * torchao >= 0.14 wants an `AOBaseConfig` OBJECT, not the string name;
      * a bare `except: return None` hid both.
    A failure is now reported, because bf16 instead of float8 is the difference
    between a model that fits and one that does not."""
    try:
        from torchao.quantization import (  # noqa: PLC0415
            Float8DynamicActivationFloat8WeightConfig,
            Float8WeightOnlyConfig,
            PerRow,
        )
        from diffusers import TorchAoConfig as DiffusersTorchAo  # noqa: PLC0415
        from diffusers.quantizers import PipelineQuantizationConfig  # noqa: PLC0415

        # Two float8 arrangements, and the difference decides whether a model
        # renders at all.
        #
        # The dynamic one quantises the ACTIVATIONS too, which is where the
        # speed comes from — and where the numerical risk lives. Qwen-Image
        # renders a uniform frame under it: a NaN, from activations whose
        # range does not survive per-row float8. Weight-only keeps the weights
        # at eight bits (so the model still fits the card it belongs on) and
        # computes in bfloat16, which costs some of the speed and none of the
        # memory. That is the right trade to make BEFORE abandoning float8 and
        # rebuilding at sixteen bits, because sixteen bits is what pushes a
        # 20 GB denoiser off the card and into streaming.
        if mode == "nf4":
            # Four-bit weights, bfloat16 activations. A different backend
            # (bitsandbytes, not torchao) because NF4 is a normal-float grid
            # fitted to how trained weights are actually distributed, and
            # nothing in torchao runs four bits on this class of card without
            # kernels that need a toolchain the app does not control.
            from diffusers import BitsAndBytesConfig as DiffusersBnb  # noqa: PLC0415

            # Layers that must not go to four bits.
            #
            # Not every weight in a denoiser is a bulk matmul. The input and
            # output projections and the time/text embedders are small, are
            # touched on every step, and carry the signal everything else is
            # conditioned on — four bits there is grain in the picture, for a
            # saving measured in megabytes. bitsandbytes matches these by
            # substring, so a name that does not exist in a given model is
            # simply ignored and the list can cover several architectures.
            keep = [
                "proj_out", "norm_out", "time_text_embed", "time_embed",
                "img_in", "txt_in", "x_embedder", "context_embedder",
                "pos_embed", "patch_embed", "caption_projection",
            ]

            def bnb(cls):
                return cls(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=t_bfloat16(),
                    # Quantising the quantisation constants: another ~0.4
                    # bits per weight, for nothing measurable.
                    bnb_4bit_use_double_quant=True,
                    llm_int8_skip_modules=keep,
                )

            mapping: dict[str, Any] = {}
            if "transformer" in components:
                mapping["transformer"] = bnb(DiffusersBnb)
                mapping["unet"] = bnb(DiffusersBnb)
            if "text_encoder" in components:
                # The DENOISER goes to four bits; the text encoder does not.
                #
                # It runs once and produces the embedding all thirty steps are
                # guided by, so error there is not diluted — it is the
                # instruction. Four bits on a prompt encoder is a well-known
                # way to get a picture that is technically about the right
                # subject and grainy everywhere. Float8 weights halve it
                # instead, which is most of the memory and none of the risk.
                # The transformers config class, not the diffusers one — the
                # two have different signatures and the text encoder is a
                # transformers model. Same reason the float8 path above builds
                # an explicit mapping rather than one config for the pipeline.
                try:
                    from transformers import (  # noqa: PLC0415
                        TorchAoConfig as TransformersTorchAo,
                    )

                    mapping["text_encoder"] = TransformersTorchAo(
                        quant_type=Float8WeightOnlyConfig()
                    )
                except Exception as exc:
                    log(job, f"text encoder stays bf16: {exc}")
            return PipelineQuantizationConfig(quant_mapping=mapping)
        ao = (
            Float8WeightOnlyConfig()
            if mode == "fp8w"
            else Float8DynamicActivationFloat8WeightConfig(granularity=PerRow())
        )
        mapping: dict[str, Any] = {}
        if "transformer" in components:
            mapping["transformer"] = DiffusersTorchAo(quant_type=ao)
            mapping["transformer_2"] = DiffusersTorchAo(quant_type=ao)
            # The denoiser is called `unet` on Stable Diffusion and SDXL and
            # `transformer` on everything since — the same component under two
            # names, and only one of them was listed here. Every SD and SDXL
            # checkpoint therefore ran in bfloat16: twice the weights on the
            # card and roughly half the matmul throughput, silently, on the
            # one class of model users bring themselves. A pipeline that has
            # no `unet` ignores the entry.
            mapping["unet"] = DiffusersTorchAo(quant_type=ao)
        if "text_encoder" in components:
            try:
                from transformers import TorchAoConfig as TransformersTorchAo  # noqa: PLC0415

                mapping["text_encoder"] = TransformersTorchAo(quant_type=ao)
            except Exception as exc:
                log(job, f"text encoder stays bf16: {exc}")
        return PipelineQuantizationConfig(quant_mapping=mapping)
    except Exception as exc:
        log(job, f"float8 unavailable ({type(exc).__name__}: {exc}); using bf16")
        return None


def _weights_bytes(path: str) -> int:
    """What the model actually weighs, measured from its own files.

    The placement decision used to trust a hand-written `vramGB`. LTX-Video is
    47.6 GB on disk — a T5-XXL text encoder plus a 13 B transformer — and the
    catalogue claimed 21, so the engine decided it fit and OOMed on the way in.
    The files cannot be wrong about their own size.

    A single-file checkpoint IS one file, so measuring it means measuring that
    file — walking the directory it was never unpacked into measures zero, and
    zero sends the placement straight back to the guess this exists to avoid."""
    if os.path.isfile(path):
        try:
            return os.path.getsize(path)
        except OSError:
            return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            if name.endswith((".safetensors", ".pth", ".bin", ".pt")):
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
    return total


# Bytes per element once a tensor has been loaded. Every floating tensor is
# converted to the pipeline's compute dtype (bfloat16) on the way in, so what
# it weighs on DISK says nothing about what it will weigh on the card.
_LOAD_DTYPE_BYTES = 2


def _loaded_bytes(path: str) -> int:
    """What these weights will occupy once loaded, not what they weigh on disk.

    The two are not the same number and the difference is not small. Z-Image
    Turbo ships its 6.15 B-parameter transformer in float32: 24.6 GB of files
    that become 12.3 GB of bfloat16 the moment `torch_dtype` is applied, and
    ~6 GB after float8. Planning against the file size made the app's own
    default model look three times too big for the card it fits on twice over
    — so it sharded, or streamed, a model that should have sat resident. That
    is the most expensive kind of wrong: it costs speed for nothing, on the
    happy path, silently.

    Read from the safetensors headers, which state every tensor's dtype and
    shape — no tensor data is touched, so a 30 GB repo is measured in
    milliseconds. Anything unreadable falls back to the file size, which is
    the old behaviour and never an underestimate.
    """
    files: list[str] = []
    if os.path.isfile(path):
        files = [path]
    else:
        for root, _dirs, names in os.walk(path):
            files += [
                os.path.join(root, n) for n in names
                if n.endswith((".safetensors", ".pth", ".bin", ".pt"))
            ]
    total = 0
    for f in files:
        if not f.endswith(".safetensors"):
            try:
                total += os.path.getsize(f)  # not introspectable; count as-is
            except OSError:
                pass
            continue
        try:
            with open(f, "rb") as fh:
                length = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(length))
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                elems = 1
                for dim in meta["shape"]:
                    elems *= dim
                dtype = str(meta["dtype"]).upper()
                if dtype.startswith(("F", "BF")):
                    total += elems * _LOAD_DTYPE_BYTES
                else:
                    # Already-quantised or integer tensors arrive as they are.
                    bits = "".join(c for c in dtype if c.isdigit())
                    total += elems * max(1, int(bits or "8") // 8)
        except Exception:
            try:
                total += os.path.getsize(f)
            except OSError:
                pass
    return total


def _largest_component_bytes(path: str) -> int:
    """The biggest single component. `enable_model_cpu_offload` streams a whole
    component at a time, so what has to fit on the card is not the model — it is
    its largest part. LTX-Video's transformer is 26 GB on its own, which is why
    per-model offload still ran out of room on a 24 GB card.

    A single file has no components to compare: it is loaded as one thing, so
    the whole file is the part that has to fit."""
    if os.path.isfile(path):
        return _loaded_bytes(path)
    best = 0
    try:
        for entry in os.listdir(path):
            child = os.path.join(path, entry)
            if os.path.isdir(child):
                best = max(best, _loaded_bytes(child))
    except OSError:
        pass
    return best


def _resident_estimate(path: str, quantised: bool) -> float:
    """Bytes this model will occupy once loaded. float8 halves the two big
    components; the VAE and the rest stay as they are, so ~0.6 of the total is
    the honest multiplier rather than 0.5.

    Measured from what the weights become in memory, not from what they weigh
    on disk — see `_loaded_bytes`."""
    return _loaded_bytes(path) * (0.62 if quantised else 1.0)


def _enable_memory_savers(pipe, tile: bool) -> None:
    """Tile the VAE in space AND time.

    `enable_tiling()` only turns on SPATIAL tiling. Temporal decoding stays off,
    so a 241-frame clip is decoded as one tensor — a single 25 GB allocation
    that fails long after the sampler has succeeded, which is the most expensive
    possible moment to run out of memory. `use_framewise_decoding` is the flag
    that makes the decoder walk the clip in 16-frame tiles instead."""
    if not tile:
        return
    for name in ("enable_vae_tiling", "enable_vae_slicing"):
        fn = getattr(pipe, name, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
    vae = getattr(pipe, "vae", None)
    if vae is None:
        return
    for name in ("enable_tiling", "enable_slicing"):
        fn = getattr(vae, name, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
    for flag in ("use_framewise_decoding", "use_framewise_encoding"):
        if hasattr(vae, flag):
            try:
                setattr(vae, flag, True)
            except Exception:
                pass
    # Walk the clip in tiles, but do NOT cross-fade between them.
    #
    # Temporal tiles default to 16 frames at an 8-frame stride, and the
    # overlap is blended by `blend_t`, which is a linear dissolve:
    #
    #     b[x] = a[-blend + x] * (1 - x/blend) + b[x] * (x/blend)
    #
    # So half of every decoded frame was a mix of two separate decodes of the
    # same moment — the exact "multiple frames blurred between them" the
    # picture showed. Striding by the full tile leaves no overlap, so
    # `blend_extent` is zero and each frame is decoded once. The decoder is
    # causal in time, which is why chunk boundaries hold without the dissolve.
    #
    # Spatial overlap is left alone: there the blend hides seams across a
    # 64 px band rather than dissolving whole frames.
    if getattr(vae, "tile_sample_min_num_frames", None):
        try:
            vae.tile_sample_stride_num_frames = vae.tile_sample_min_num_frames
        except Exception:
            pass
    log(
        "engine",
        "vae tiling: "
        + ", ".join(
            f"{f}={getattr(vae, f, None)}"
            for f in ("use_tiling", "use_slicing", "use_framewise_decoding")
        ),
    )


# Held back on any card that drives a monitor: the desktop, the browser and the
# compositor all allocate while a render runs, and a card that is full to the
# last byte takes the whole session down with it, not just the job.
DISPLAY_RESERVE_BYTES = 8 * 1024**3
# …but never more than this share of a card. The 8 GB above is right for the
# 16-to-48 GB cards this is usually run on and absurd on a 6 GB laptop GPU,
# where it would reserve the entire card and leave the app nothing — a reserve
# that big does not protect the desktop, it just refuses to render. A share
# keeps the same promise on hardware this was never measured on: the desktop
# always gets something, the app always gets most of it.
DISPLAY_RESERVE_SHARE = 0.3
# Breathing room ON TOP of what the desktop is measured to be holding. The
# desktop's footprint moves — a browser opens a tab, the compositor picks up a
# second monitor — and this is the slack that absorbs that without the render
# and the screen fighting over the same megabyte.
DISPLAY_HEADROOM_BYTES = 2 * 1024**3
# What a card that drives the screen may hold STEADILY, and what it may touch
# for a moment. Weights are steady — they sit there for the whole run — so
# they are held to the fair-use share; the rest is room for a decode or an
# attention peak. On the 24 GB cards this was tuned against that
# is 16 GB steady and 20 GB at the peak, which with a headless second card is
# a 40 GB working set and 44 GB at full stretch.
FAIR_USE_SHARE = 0.66

# What each card already had on it before this worker allocated anything,
# sampled once. That is the desktop's real footprint: not a share of the card,
# not a guess, the number itself.
_BASELINE_USED: dict[int, int] = {}


def _baseline_used(t, index: int) -> int:
    """Bytes held on a card by everything that is not this worker."""
    if index not in _BASELINE_USED:
        try:
            free, total = t.cuda.mem_get_info(index)
            _BASELINE_USED[index] = max(0, int(total) - int(free))
        except Exception:
            return 0
    return _BASELINE_USED[index]


def _display_reserve(total: int, used: int = -1) -> int:
    """What to keep free on a card that is drawing the screen.

    MEASURED, with a flat share only as the ceiling. A desktop holding 3.4 GB
    does not need 7.2 GB held back for it, and the difference is not academic:
    on a 24 GB card it is the margin between a 16.6 GB text encoder visiting
    the card and streaming layer by layer instead. The old rule reserved a
    third of the card whether the screen wanted it or not.

    The share stays as an upper bound because the measurement is a SAMPLE: it
    is taken when the worker starts, and a desktop that later opens something
    heavy must not be able to push the reserve arbitrarily high.
    """
    ceiling = min(DISPLAY_RESERVE_BYTES, int(total * DISPLAY_RESERVE_SHARE))
    measured = (
        ceiling if used < 0
        else max(DISPLAY_HEADROOM_BYTES, min(ceiling, used + DISPLAY_HEADROOM_BYTES))
    )
    # Whichever is LARGER: what the desktop measurably needs, or what the
    # fair-use share says this app may not exceed. The measurement protects
    # the screen; the share protects the headroom that a peak allocation
    # needs, which no measurement of the desktop can see coming.
    return max(measured, int(total * (1 - FAIR_USE_SHARE)))


# Room left on every card for the forward pass itself.
#
# Weights are not the whole story and planning as if they were is how a model
# that "fits" dies two seconds later: a video transformer's activations are
# gigabytes on their own, and they are allocated per step, after everything is
# already resident. A 21 GB transformer packed onto a 24 GB card leaves 0.7 GB
# for a pass that wanted 2.85 GB — which is not a near miss, it is the wrong
# question. Video keeps more back than stills because it carries every frame
# of the clip through the attention at once.
ACTIVATION_RESERVE_VIDEO = 4 * 1024**3
ACTIVATION_RESERVE_IMAGE = 3 * 1024**3

# What the latent grid costs, per axis. LTX-2's VAE compresses 32x in each
# spatial axis and 8x in time, so a clip's token count — the only quantity the
# denoiser's working set actually tracks — is (w/32)*(h/32)*(frames/8).
LATENT_SPATIAL = 32
LATENT_TEMPORAL = 8

# How many token-sized tensors the pass holds at its peak, counted off the
# LTX-2 block rather than guessed: the per-token modulation table is nine
# hidden-widths per token and it exists TWICE at peak (the embedding computed
# once per step, plus the block's shifted copy of it), the hidden state and
# its residual, q/k/v and the attention output, and change for norms and
# rotary. The feed-forward's 8x intermediate — which would dwarf all of this —
# is absent because the adapter slices it over tokens (see
# `ltx2_adapter.chunk_feed_forwards`). Twenty-six over-estimates the set, and
# over-estimating is the right direction: reserving too much costs a slower
# placement, reserving too little costs the whole render.
BLOCK_TENSORS = 26

# The width of one token, when the model will not say. 4096 is LTX-2's, and a
# wrong guess here only scales a reserve that is floored anyway.
DEFAULT_HIDDEN = 4096


def _hidden_dim(pipe) -> int:
    """The denoiser's hidden size, asked of the model rather than assumed."""
    cfg = getattr(getattr(pipe, "transformer", None), "config", None)
    for attr in ("inner_dim", "hidden_size", "num_attention_heads"):
        value = getattr(cfg, attr, None) if cfg is not None else None
        if attr == "num_attention_heads":
            head = getattr(cfg, "attention_head_dim", None)
            value = value * head if value and head else None
        if isinstance(value, int) and value > 0:
            return value
    return DEFAULT_HIDDEN


def _activation_reserve(spec: dict[str, Any], pipe: Any = None) -> int:
    """Room to leave free on every card for the forward pass itself.

    This was a flat 4 GB for any clip, which is the same mistake the tiling
    decision used to make and was fixed for: a reserve is a property of the
    CLIP, not of the model. 4 GB is generous for a short 768x432 render and
    nowhere near enough for a long one at three times the width, and the way
    it fails is the expensive way — the weights fit under a reserve that was
    never going to hold the pass, so the denoiser is placed RESIDENT, and the
    run dies partway through sampling. Measured on this machine: a 19 GB
    denoiser placed on a 24 GB card under the flat reserve left 5.8 GB for a
    pass that wanted more, and died with the other card sitting idle.

    So it scales with the token count, which is what the working set tracks.

    The old flat value stays as the FLOOR. Every clip that fits today reserves
    exactly what it reserved before, so nothing that works can start failing;
    the scaling only ever asks for more, and only for clips big enough to
    need it.
    """
    floor = (
        ACTIVATION_RESERVE_VIDEO
        if spec.get("kind") == "i2v"
        else ACTIVATION_RESERVE_IMAGE
    )
    clip = spec.get("_clip") or {}
    width, height = int(clip.get("width") or 0), int(clip.get("height") or 0)
    frames = int(clip.get("frames") or 0)
    if width <= 0 or height <= 0 or frames <= 0:
        return floor
    tokens = (
        math.ceil(width / LATENT_SPATIAL)
        * math.ceil(height / LATENT_SPATIAL)
        * math.ceil(frames / LATENT_TEMPORAL)
    )
    # Classifier-free guidance runs the conditional and unconditional in one
    # batch, which doubles every activation. The distilled path runs at CFG 1
    # and says so by setting batch 1.
    batch = max(1, int(clip.get("batch") or 1))
    return max(floor, batch * tokens * _hidden_dim(pipe) * 2 * BLOCK_TENSORS)

_display_cache: set[int] | None = None


def _display_devices() -> set[int]:
    """Indices of the cards with a display attached, asked of nvidia-smi once.

    Unknowable is not the same as none: if the query fails there is no evidence
    a card drives a monitor, so no reserve is applied and the machine behaves
    exactly as it did before."""
    global _display_cache
    if _display_cache is not None:
        return _display_cache
    found: set[int] = set()
    if not FAKE:
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,display_active",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout
            for line in out.splitlines():
                index, _, active = line.partition(",")
                if active.strip().lower() == "enabled":
                    found.add(int(index.strip()))
        except Exception:
            found = set()
    _display_cache = found
    return found


# Held back on the card that draws the screen, so the desktop never competes
# with a render for memory. Cards with nothing plugged into them keep nothing:
# there is no compositor on them to protect, and the activation reserve below
# is what stops a card being filled to its last byte.



def _budget_override() -> dict[int, int]:
    """An explicit per-card allowance, from `AIPRO_MEDIA_VRAM_BUDGET`.

    Format is `index:gigabytes`, comma separated — `0:16,1:24` means "you may
    use 16 GB of card 0 and all 24 of card 1". It exists because the derived
    number cannot know things the owner of the machine does: which card the
    monitors are really on, how much the desktop actually needs, whether
    anything else is sharing the box. A stated budget beats an inferred one,
    and it is still capped by what is genuinely free.
    """
    raw = os.environ.get("AIPRO_MEDIA_VRAM_BUDGET", "").strip()
    if not raw:
        return {}
    out: dict[int, int] = {}
    for part in raw.split(","):
        if ":" not in part:
            continue
        idx, gb = part.split(":", 1)
        try:
            out[int(idx.strip())] = int(float(gb.strip()) * 1024**3)
        except ValueError:
            continue
    return out


def _usable_free(t, index: int) -> int:
    """Free VRAM this app is allowed to plan against on one card."""
    free, total = t.cuda.mem_get_info(index)
    stated = _budget_override().get(index)
    if stated is not None:
        # Never more than is actually free, whatever was asked for — the
        # budget is permission, not an assertion about the hardware.
        return max(0, min(int(free), stated))
    # The rule: a card that drives a monitor keeps 8 GB for the desktop, and
    # a card that drives nothing gives up everything. Computed from TOTAL
    # rather than from free, so the answer is a stable allowance rather than a
    # reading that moves whenever something else allocates — then capped by
    # what is genuinely free, because an allowance is not a promise.
    #
    # The 8 GB is the breathing room on the card that needs it. A headless
    # card has no desktop to protect, so taking a further slice off it would
    # be caution with nothing to be cautious about.
    reserve = (
        _display_reserve(int(total), _baseline_used(t, index))
        if index in _display_devices()
        else 0
    )
    return max(0, min(int(free), int(total) - reserve))


def _ltx2_decode_bytes(width: int, height: int, frames: int) -> int:
    """What decoding this clip in one piece costs, in bytes.

    The LTX-2 decoder finishes at full output resolution with its widest
    residual stage — 128 channels — and the peak is that tensor plus the
    couple of buffers a residual block holds at once. Everything before it is
    smaller, because every earlier stage is at a lower resolution.

    Deliberately an over-estimate. Guessing high costs some detail on a clip
    that would just have fit; guessing low costs the entire sampling run,
    which on 40 steps is ten minutes thrown away.
    """
    return int(frames) * int(width) * int(height) * 128 * 2 * 3


def _fit_temporal_tiles(
    pipe, width: int, height: int, frames: int, free: int, job: str
) -> None:
    """Make the temporal tile as long as the card can hold.

    Every tile boundary is a place the decoder starts over. The default 16
    frames is a constant chosen without knowing the card; this asks how many
    frames actually fit and uses that — the fewest boundaries is the best
    picture.

    The tiles overlap by ONE latent frame. Zero overlap was tried first, on
    the argument that blending is a cross-fade and cross-fades ghost — and it
    replaced a subtle blur with something worse: a hard visible stutter at
    every boundary, frames that read as skipped or wrong, reported by ear and
    eye within a day. A single latent frame is the narrowest dissolve the VAE
    can express; it hides the restart without smearing motion around it.

    Snapped to the VAE's temporal compression: a tile that is not a whole
    number of latent frames cannot be decoded as one piece.
    """
    vae = getattr(pipe, "vae", None)
    if vae is None or not getattr(vae, "tile_sample_min_num_frames", 0):
        return
    step = int(getattr(vae, "temporal_compression_ratio", 8) or 8)
    per_frame = max(1, _ltx2_decode_bytes(width, height, 1))
    fits = int(free // per_frame) // step * step
    # Never below the model's own default — if even that will not fit, tiling
    # smaller will not save the run, and a hundred one-frame tiles would be
    # a hundred seams.
    chosen = max(int(vae.tile_sample_min_num_frames), min(fits, int(frames)))
    try:
        vae.tile_sample_min_num_frames = chosen
        vae.tile_sample_stride_num_frames = max(step, chosen - step)
    except Exception:
        return
    log(
        job,
        f"decoding in {chosen}-frame tiles, dissolving across {step} shared "
        "frames at each boundary",
    )


def _exec_device(pipe) -> int:
    """The card this pipeline actually computes on. Offload hooks record it,
    so this asks rather than assuming cuda:0 — the whole point of choosing the
    emptiest card is lost if the estimate is made against a different one."""
    for attr in ("_offload_device", "_execution_device"):
        dev = getattr(pipe, attr, None)
        index = getattr(dev, "index", None)
        if isinstance(index, int):
            return index
    return 0


def _emptiest_device(t) -> int:
    """The card with the most room. Always picking cuda:0 wastes a second GPU
    and OOMs against whatever else is using the display. A card driving a
    monitor counts only the memory left after its reserve, so a free second
    card wins even when the display card looks emptier on paper."""
    best, most = 0, -1
    for i in range(t.cuda.device_count()):
        free = _usable_free(t, i)
        if free > most:
            best, most = i, free
    return best


def _mode(pipe, mode: str, detail: str = "") -> None:
    """Record WHERE the work is happening, in the three words the UI shows.

    vram    every weight on the cards; nothing crosses the bus per step
    hybrid  weights live in system RAM and are streamed to a card to compute
    ram     no card at all — correct, and slower by two orders of magnitude

    One name set, decided at the only place that knows (the placement), and
    carried on the pipeline so every progress event can report it. The user
    asked to see which of the three a run is in, and inferring it in the UI
    from a log line would be a second opinion able to disagree with this one.
    """
    pipe._aipro_mode = mode
    pipe._aipro_mode_detail = detail


def _place(pipe, gpus: int, spec: dict[str, Any], offload: str = "") -> None:
    """Put the model where it runs fastest among the placements that FIT.

    Three rungs, chosen by measurement rather than by a hand-written number:
      resident        — the whole model sits on one card
      model offload   — one component at a time is moved in
      sequential      — one *layer* at a time; the only thing that fits a
                        26 GB transformer on a 24 GB card
    """
    t = torch()
    # Which rung this pipeline is on, recorded so a later retry can tell
    # whether it would be stepping DOWN or back up. Without it the OOM ladder
    # always restarted at "model", so a model already streaming layer by layer
    # — the lightest placement there is — was retried with a HEAVIER one.
    pipe._aipro_offload = offload or "resident"
    tile = spec.get("kind") == "i2v" or spec.get("maxPixels", 0) > 1_000_000
    _enable_memory_savers(pipe, tile)

    has_moe = hasattr(pipe, "transformer_2") and getattr(pipe, "transformer_2") is not None
    if gpus >= 2 and has_moe and not offload:
        # Wan 2.2 is a two-expert MoE: one expert per card, no offload at all.
        pipe.to("cuda:0")
        pipe.transformer_2.to("cuda:1")
        _mode(pipe, "vram", "2 cards, one expert each")
        return
    if gpus < 1:
        pipe.to("cpu")
        _mode(pipe, "ram", "no cuda device")
        return

    main = _emptiest_device(t)
    # Plan against what this app may use, not against every free byte: on a
    # card that drives a monitor the reserve is already subtracted here, so a
    # model that would only fit by eating the desktop's memory drops a rung
    # instead.
    free = _usable_free(t, main)
    if main in _display_devices():
        log(
            "engine",
            f"cuda:{main} drives a display — keeping "
            f"{_display_reserve(int(t.cuda.mem_get_info(main)[1]), _baseline_used(t, main)) / 1e9:.1f} GB "
            f"free for it ({_baseline_used(t, main) / 1e9:.1f} GB in use "
            f"+ {DISPLAY_HEADROOM_BYTES / 1e9:.0f} GB headroom)",
        )
    resident = float(spec.get("_residentBytes") or float(spec.get("vramGB", 20)) * 1e9)
    largest = float(spec.get("_largestBytes") or resident)

    def sequential() -> None:
        log("engine", f"streaming {spec.get('id')} layer by layer via cuda:{main} — {_vram()}")
        _mode(pipe, "hybrid", "layer by layer from RAM")
        fn = getattr(pipe, "enable_sequential_cpu_offload", None)
        if callable(fn):
            fn(device=f"cuda:{main}")
        else:
            pipe.enable_model_cpu_offload(device=f"cuda:{main}")

    # Two cards beat one card plus system RAM.
    #
    # Before this, a model too big for one card went straight to streaming
    # from RAM even with a second card sitting idle — which is the wrong
    # trade by an order of magnitude: a PCIe hop between two GPUs is nothing
    # next to pulling every layer across the bus from host memory for every
    # step. So if it fits the cards TOGETHER, it goes on the cards together.
    # With more than one card, try the cards before trying system RAM — and
    # decide it by MEASUREMENT inside `_shard_across` rather than by an
    # estimate out here. Every estimate available at this point is parameter
    # arithmetic, which reports a quantised model at its unquantised size; a
    # gate built on that number skipped the split and packed 22.6 GB onto a
    # 24 GB card, which then died on a 2.85 GB allocation.
    # Every card before any host memory.
    #
    # The pool is the CARDS, not one card: two 24 GB cards with an 8 GB
    # display reserve are 40 GB of usable VRAM, and a model that fits in 40 GB
    # has no business streaming from RAM. Splitting costs one activation
    # handover per step at the seam between the halves; streaming costs every
    # weight of every layer crossing PCIe on every step. There is no size at
    # which the second is the better trade.
    #
    # Tried on the first placement when one card is short, and tried AGAIN as
    # its own rung when a resident attempt has just failed — which is how a
    # model that OOMs on one card now reaches the second card instead of
    # dropping straight to hybrid.
    # Does it FIT here, weights and forward pass together? That is the only
    # question worth asking, and it used to be asked as "is it bigger than
    # half a card" — a heuristic that split models which fit whole. Measured
    # on two 24 GB cards: a 12.7 GB model with 17.6 GB usable was sharded, so
    # every step paid an activation handover across PCIe that a resident
    # placement does not pay at all, AND the second card was tied up holding
    # half a model it did not need to hold.
    keep = _activation_reserve(spec, pipe)
    fits_one_card = resident + keep <= free
    if gpus >= 2 and offload in ("", "shard") and (
        offload == "shard" or not fits_one_card
    ):
        if _shard_across(pipe, t, gpus, spec):
            pipe._aipro_offload = "shard"
            _mode(pipe, "vram", f"{gpus} cards")
            return
        if offload == "shard":
            log("engine", "the cards together cannot hold it — offloading")

    if offload == "sequential" or largest > free * 0.85:
        sequential()
        return
    if offload == "model" or resident > free * 0.80:
        log("engine", f"offloading {spec.get('id')} via cuda:{main} — {_vram()}")
        _mode(pipe, "hybrid", "one component at a time")
        pipe.enable_model_cpu_offload(device=f"cuda:{main}")
        return

    # Everything on one card. Splitting encoders across cards looked like free
    # headroom and was not: it spread one model over two devices, so a later
    # model had to fit around the leftovers of the last one.
    log("engine", f"placing {spec.get('id')} on cuda:{main} — {_vram()}")
    _mode(pipe, "vram", f"cuda:{main}")
    pipe.to(f"cuda:{main}")


# What the last measurement saw, kept so a rejected fit can still say how big
# the thing actually was — the number every other estimate here gets wrong.
_last_measured = [0]


def _place_measured(module, t, device: int, budget: int, name: str) -> int:
    """Put a module on a card and report what it ACTUALLY cost.

    Every size estimate in this file is arithmetic on parameter counts, and
    that arithmetic lies about a quantised model: torchao's tensors report the
    dtype they present, not the bytes they occupy, so a float8 transformer
    measures as its bfloat16 self. Deciding placement on that number is how a
    21 GB model was planned as 42 GB — or worse, planned as fitting when it
    did not.

    So this asks the allocator. Returns the bytes used, or -1 when the module
    did not fit the budget, in which case it is back on the CPU and the cache
    is clear — nothing is left half-placed.
    """
    before = t.cuda.memory_allocated(device)
    try:
        module.to(f"cuda:{device}")
    except Exception as exc:
        if not is_oom(exc):
            raise
        module.to("cpu")
        t.cuda.empty_cache()
        return -1
    used = t.cuda.memory_allocated(device) - before
    _last_measured[0] = used
    if used > budget:
        log(
            "engine",
            f"{name} measured {used / 1e9:.1f} GB on cuda:{device}, over its "
            f"{budget / 1e9:.1f} GB budget — moving it back",
        )
        module.to("cpu")
        t.cuda.empty_cache()
        return -1
    return used


def _shard_across(pipe, t, gpus: int, spec: dict[str, Any]) -> bool:
    """Split the denoiser over the cards; keep everything else off them.

    A 21 GB transformer plus a 12 GB prompt encoder plus connectors and VAEs
    is ~38 GB of weights, and two 24 GB cards cannot hold that AND leave room
    for a video forward pass. Almost none of it has to be resident at once:
    the encoder runs before the first step and never again, the VAE runs after
    the last. Only the denoiser runs every step.

    So the denoiser goes on the cards and stays; everything else waits in RAM
    and is brought over for its own pass. That is one transfer per render
    rather than one per step, which is the whole difference from streaming.

    Placement is MEASURED, never estimated — see `_place_measured`.
    """
    try:
        from accelerate import cpu_offload_with_hook, dispatch_model  # noqa: PLC0415
        from accelerate.utils import infer_auto_device_map  # noqa: PLC0415
    except Exception as exc:
        log("engine", f"cannot shard across cards ({exc}); streaming instead")
        return False

    keep = _activation_reserve(spec, pipe)
    budget = {i: max(0, _usable_free(t, i) - keep) for i in range(gpus)}
    log(
        "engine",
        "weight budget " + ", ".join(
            f"cuda:{i} {b / 1e9:.1f} GB" for i, b in budget.items()
        ) + f" (holding {keep / 1e9:.1f} GB per card back for the pass)",
    )
    # A clip big enough that the pass alone claims every card leaves nothing
    # to shard INTO. Saying so and dropping to streaming is the honest answer:
    # the weights then visit the card a layer at a time and the whole card is
    # the pass's, which is slower and finishes — where a shard built from
    # zero-sized budgets is an arrangement that cannot run at all.
    if not budget or not any(budget.values()):
        log(
            "engine",
            "the forward pass alone claims every card at this size — "
            "streaming the weights instead, which is slower but fits",
        )
        return False

    named = [
        (n, getattr(pipe, n, None))
        for n in ("transformer", "transformer_2", "text_encoder", "connectors",
                  "vae", "audio_vae", "vocoder")
    ]
    modules = [(n, m) for n, m in named if m is not None and hasattr(m, "to")]
    if not modules:
        return False

    # Which module earns the VRAM is decided by how OFTEN it runs, not by how
    # big it is. The transformer runs on every one of the twenty steps; the
    # prompt encoder runs once before the first and never again, and the VAEs
    # once after the last. So the transformer is resident and everything else
    # commutes — one transfer per render instead of one per step.
    #
    # Named rather than inferred from size: they happen to coincide here, but
    # "biggest" is not the property that matters and a checkpoint where they
    # diverge would put the wrong thing on the card, silently and slowly.
    per_step = [nm for nm in modules if nm[0] in ("transformer", "transformer_2")]
    once = [nm for nm in modules if nm not in per_step]
    if not per_step:
        return False
    name, denoiser = per_step[0]
    # The denoiser goes on the roomiest card, and the parts that commute
    # execute on a DIFFERENT one.
    #
    # This is the failure that survived every other fix: the encoder was
    # hooked to run on the same card the denoiser had just filled, so a 12 GB
    # model was moved onto 9 GB of resident transformer and the pass died
    # asking for 368 MB. Splitting the denoiser did not help, because both
    # halves were on cards the encoder would then land on.
    main = max(budget, key=lambda i: budget[i])
    visiting = min(budget, key=lambda i: budget[i]) if gpus > 1 else main
    # Splitting the denoiser is the LAST resort, not the first. Split, it
    # occupies both cards, which leaves the encoder nowhere to visit that is
    # not already full — so the run dies on the card the split was meant to
    # relieve. Whole on one card, with the other kept clear for the parts that
    # come and go, is the arrangement that actually has room for both.
    log(
        "engine",
        f"denoiser wants cuda:{main} whole; visitors will run on cuda:{visiting}",
    )

    try:
        used = _place_measured(denoiser, t, main, budget[main], name)
        measured_bytes = _last_measured[0] or budget[main]
        if used >= 0:
            log("engine", f"{name} resident on cuda:{main} — {used / 1e9:.1f} GB measured")
        else:
            # Too big for one card. Split it layer-wise across all of them,
            # against the same budgets that just proved insufficient alone.
            # accelerate sizes modules the same way everything else does —
            # by presented dtype — so it thinks this model is `bias` times
            # bigger than it is. Rather than fight that, the budgets are
            # scaled by the SAME factor, measured a moment ago: the ratio of
            # what it claims to what the allocator actually took. Both sides
            # of the comparison are then in the same units.
            reported = sum(
                p.numel() * p.element_size() for p in denoiser.parameters()
            )
            bias = max(1.0, reported / max(1, measured_bytes))
            scaled = {i: int(b * bias) for i, b in budget.items()}
            log(
                "engine",
                f"{name} measures {measured_bytes / 1e9:.1f} GB but reports "
                f"{reported / 1e9:.1f} GB — splitting against budgets scaled "
                f"{bias:.2f}x",
            )
            # No CPU lane, and that is the safety, not a limitation. This
            # denoiser runs every step: a layer that spills to RAM comes back
            # through an offload hook, and a hooked float8 tensor decodes to
            # noise. So the split either fits the CARDS or it does not
            # happen — the caller falls back to the bfloat16 streaming
            # rebuild, which is slower and correct. This is also what stops a
            # big clip's honest reserve from being quietly eaten: budgets of
            # {0, 7} GB used to "split" a 19 GB denoiser anyway, and the run
            # died mid-sampling with the other card idle.
            limits: dict[Any, str] = {
                i: f"{scaled[i] // 1024**2}MiB" for i in scaled
            }
            limits["cpu"] = "0MiB"
            # A transformer BLOCK is the unit of the split, never anything
            # inside one. A block's forward is full of raw tensor math —
            # modulation shifts, residual adds — that no hook mediates, so a
            # block cut in half computes with tensors on two cards and dies
            # with "Expected all tensors to be on the same device". LTX-2
            # declares no `_no_split_modules`, but `_repeated_blocks` names
            # the same class, so it serves as the fallback.
            no_split = list(
                getattr(denoiser, "_no_split_modules", None)
                or getattr(denoiser, "_repeated_blocks", None)
                or []
            )
            try:
                dmap = infer_auto_device_map(
                    denoiser,
                    max_memory=limits,
                    no_split_module_classes=no_split,
                )
            except ValueError:
                dmap = {"": "disk"}
            if any(not isinstance(d, int) for d in dmap.values()):
                log(
                    "engine",
                    f"{name} does not fit the cards once the pass has its "
                    f"{sum(scaled.values()) / bias / 1e9:.1f} GB — not splitting",
                )
                return False
            # The model's forward ENDS in raw math too: the output modulation
            # adds `scale_shift_table` (a root parameter) and the timestep
            # embedding to the LAST block's output, with no module boundary
            # for a hook to move anything at. Measured failure: table and
            # `time_embed` assigned to cuda:0, last block on cuda:1 — dead at
            # the first step's tail. So everything that raw math touches is
            # pinned to the last block's card. All of it together is a few
            # hundred MB against budgets in the tens of GB.
            block_keys = [k for k in dmap if "transformer_blocks." in k]
            if block_keys:
                tail_of = dmap[max(
                    block_keys,
                    key=lambda k: int(
                        k.rsplit("transformer_blocks.", 1)[1].split(".")[0]
                    ),
                )]
                tail_names = (
                    "time_embed", "audio_time_embed",
                    "norm_out", "proj_out",
                    "audio_norm_out", "audio_proj_out",
                    "scale_shift_table", "audio_scale_shift_table",
                )
                for k in list(dmap):
                    if k.split(".", 1)[0] in tail_names:
                        dmap[k] = tail_of
            dispatch_model(denoiser, device_map=dmap)
            log("engine", f"{name} split across {gpus} cards")

        # CHAINED, which is the whole trick.
        #
        # `cpu_offload_with_hook` on its own moves a module to the card for
        # its forward and leaves it there — it has no idea when it is done.
        # Hooked up singly, the encoder (12 GB) and the connectors (6 GB) both
        # arrived on the visiting card and neither left, so 19 GB piled up on
        # a card that was supposed to host one of them at a time. Passing each
        # module the PREVIOUS one's hook is what tells it to evict its
        # predecessor as it arrives, so only one is ever resident.
        hook = None
        for other_name, module in per_step[1:] + once:
            # A visitor has to fit the card it visits, WHOLE — that is what
            # visiting means. The LTX-2 prompt encoder does not: 23.5 GB of
            # Gemma against a 24 GB card that also keeps the desktop's 8 GB.
            # Hooked like the others it OOMs at first use, so an oversized
            # visitor streams layer by layer instead. It runs once per prompt
            # (and not at all when the prompt is cached), so the slow lane is
            # the right lane for it.
            size = sum(
                p.numel() * p.element_size() for p in module.parameters()
            )
            if size > budget[visiting]:
                from accelerate import cpu_offload  # noqa: PLC0415

                log(
                    "engine",
                    f"{other_name} is {size / 1e9:.1f} GB — more than "
                    f"cuda:{visiting} allows; it will stream layer by layer "
                    "when it runs",
                )
                cpu_offload(module, execution_device=t.device(f"cuda:{visiting}"))
                continue
            _, hook = cpu_offload_with_hook(
                module,
                execution_device=t.device(f"cuda:{visiting}"),
                prev_module_hook=hook,
            )
            log(
                "engine",
                f"{other_name} stays in RAM, visits cuda:{visiting} one at a "
                f"time (denoiser has cuda:{main})",
            )
        # The denoiser sits on one card and the pipeline's working tensors on
        # the other, so every forward crosses a device boundary. Placement put
        # the weights where they belong; nothing yet moves the TENSORS, and a
        # module placed with a plain `.to()` has no hook to do it.
        #
        # This is what "a cross-device placement defect; moving to model
        # offload" was in the log: Qwen-Image sharded cleanly, filled cuda:1,
        # and died on the first forward with its prompt embeds still on
        # cuda:0 — then fell to streaming, on a machine with 20 GB of free
        # card. The bridge was written for exactly this and was only ever
        # applied on the LTX-2 path.
        _bridge_devices(denoiser, t)
        log("engine", f"placed {spec.get('id')} — {_vram()}")
        return True
    except Exception as exc:
        # Give the cards back before falling through.
        #
        # A split that dies halfway leaves every module it already moved
        # sitting on a card, and the caller's next arrangement is then planned
        # — and run — against a machine that looks full. Measured: a failed
        # Qwen-Image split left cuda:0 with 0.1 GB free, so the streaming
        # fallback that followed had one card to work with instead of two, on
        # a box where nothing else was running. The exception is scrubbed
        # first for the same reason the OOM ladder scrubs: a traceback holds
        # every frame of the failed pass, and those frames hold its tensors.
        exc.__traceback__ = None
        log("engine", f"placement failed ({type(exc).__name__}: {exc}); streaming instead")
        from accelerate.hooks import remove_hook_from_module  # noqa: PLC0415

        # The hooks the split already installed would otherwise outlive it
        # and pull those modules back onto a card under the next arrangement.
        for _name, module in modules:
            try:
                remove_hook_from_module(module, recurse=True)
                module.to("cpu")
            except Exception:
                pass
        import gc  # noqa: PLC0415

        gc.collect()
        if t.cuda.is_available():
            t.cuda.empty_cache()
        log("engine", f"cards released after the failed split — {_vram()}")
        return False


def _bridge_devices(module, t) -> None:
    """Ferry a module's inputs to its card and its outputs back, per call.

    The resident denoiser lives on one card while the pipeline's working
    tensors live where the visitors run — so every forward crosses a device
    boundary. accelerate has a hook for this, but its init re-wraps every
    parameter, and re-wrapping a torchao float8 tensor flattens it into
    garbage. This does only the safe half of that hook's job: tensors in, run,
    tensors out, parameters never touched. On a module whose inputs already
    arrive on the right card it is a no-op per tensor.
    """
    # Applied by `_shard_across` for every model, and again by the LTX-2
    # loader for historical reasons — wrapping twice would ferry every tensor
    # twice, so the second call is a no-op.
    if getattr(module, "_aipro_bridged", False):
        return
    inner = module.forward
    home = next(module.parameters()).device

    def _move(value, device):
        if t.is_tensor(value):
            return value.to(device)
        if isinstance(value, (list, tuple)):
            moved = [_move(v, device) for v in value]
            return type(value)(moved) if isinstance(value, tuple) else moved
        return value

    def bridged(*args, **kwargs):
        src = next(
            (v.device for v in (*args, *kwargs.values()) if t.is_tensor(v)),
            home,
        )
        out = inner(
            *[_move(a, home) for a in args],
            **{k: _move(v, home) for k, v in kwargs.items()},
        )
        # Callers do scheduler math on these next to tensors that stayed on
        # the source device, so the answer goes back to where the question
        # came from.
        return _move(out, src)

    module.forward = bridged
    module._aipro_bridged = True


def _split_cfg_batch(module, t) -> None:
    """Run a CFG-batched forward as two sequential halves, transparently.

    Classifier-free guidance stacks the conditional and unconditional inputs
    into one batch of two, which doubles the activation memory of every step —
    and that doubled peak is exactly what does not fit beside a denoiser held
    resident on a 24 GB card. The math does not need them together: no layer
    in this transformer mixes information across the batch, so two batch-one
    passes concatenated are bit-for-bit the batched result, at half the peak.

    Installed OUTSIDE the device bridge, so each half is ferried and computed
    alone. A batch of one (the distilled path, or any non-CFG call) passes
    straight through — this costs nothing where it is not needed. Only worth
    installing on a RESIDENT denoiser: under streaming placements the weights
    are the per-step cost, and two passes would stream them twice.
    """
    inner = module.forward

    def _half(value, half):
        if t.is_tensor(value) and value.shape and value.shape[0] == 2:
            return value[half : half + 1]
        if isinstance(value, (list, tuple)):
            parts = [_half(v, half) for v in value]
            return type(value)(parts) if isinstance(value, tuple) else parts
        return value

    def split(*args, **kwargs):
        tensors = [v for v in (*args, *kwargs.values()) if t.is_tensor(v)]
        if not tensors or any(
            not v.shape or v.shape[0] != 2 for v in tensors
        ):
            return inner(*args, **kwargs)
        halves = [
            inner(
                *[_half(a, h) for a in args],
                **{k: _half(v, h) for k, v in kwargs.items()},
            )
            for h in (0, 1)
        ]
        if all(t.is_tensor(h) for h in halves):
            return t.cat(halves)
        if all(isinstance(h, tuple) for h in halves):
            return tuple(t.cat(pair) for pair in zip(*halves))
        # An output shape this does not understand cannot be recombined —
        # recompute batched rather than guess. Correctness outranks the peak.
        return inner(*args, **kwargs)

    module.forward = split


def _peft_compat() -> None:
    """Let peft ≥ 0.19 (which transformers 5's adapter loading needs) run on
    torchao 0.15, the last torchao with CUDA kernels for torch 2.9.1.

    peft's `is_torchao_available` RAISES below torchao 0.16 — and it is asked
    on every LoRA injection, so every adapter failed. peft still carries the
    pre-0.18 torchao path (AffineQuantizedTensor) that 0.15 provides, and 0.18
    ran adapters on 0.15 here without fault; the check is the only obstacle.
    Rebinds the function everywhere peft imported it by name. Idempotent."""
    import importlib.util  # noqa: PLC0415

    try:
        import peft.import_utils as iu  # noqa: PLC0415
    except ImportError:
        return
    if getattr(iu.is_torchao_available, "_aipro", False):
        return

    def is_torchao_available() -> bool:
        return importlib.util.find_spec("torchao") is not None

    is_torchao_available._aipro = True  # type: ignore[attr-defined]
    original = iu.is_torchao_available
    for name, mod in list(sys.modules.items()):
        if (name == "peft" or name.startswith("peft.")) and \
                getattr(mod, "is_torchao_available", None) is original:
            mod.is_torchao_available = is_torchao_available
    for cached in ("is_torchao_ge_v0_18_0",):
        fn = getattr(iu, cached, None)
        if hasattr(fn, "cache_clear"):
            fn.cache_clear()


def _flat_clip_names(sd, flat: list[str]):
    """`text_encoder.text_model.X` -> `text_encoder.X` for each encoder in
    `flat`; every other key (and a non-dict) passes through unchanged."""
    if not isinstance(sd, dict) or not flat:
        return sd
    out = {}
    for k, v in sd.items():
        for enc in flat:
            head = f"{enc}.text_model."
            if k.startswith(head):
                k = f"{enc}." + k[len(head):]
                break
        out[k] = v
    return out


@contextlib.contextmanager
def _flat_clip_lora_keys(pipe):
    """Load SD/SDXL adapters onto transformers 5's CLIP.

    transformers 5 flattened CLIPTextModel — `text_model.encoder.layers.N` is
    now `encoder.layers.N` — but diffusers still converts kohya text-encoder
    keys to the old names. Nothing then matches, PEFT gets no ranks, and the
    load dies on `IndexError: list index out of range`. This renames the
    converted keys (and their alphas) for the one call, only for encoders
    that really are flat; on transformers 4 it changes nothing."""
    flat = [
        n for n in ("text_encoder", "text_encoder_2")
        if getattr(pipe, n, None) is not None
        and not hasattr(getattr(pipe, n), "text_model")
    ]
    convert = getattr(pipe, "lora_state_dict", None)
    if not flat or convert is None:
        yield
        return

    def renamed(*args, **kwargs):
        got = convert(*args, **kwargs)
        if isinstance(got, tuple):
            return tuple(_flat_clip_names(x, flat) for x in got)
        return _flat_clip_names(got, flat)

    pipe.lora_state_dict = renamed  # instance attribute shadows the classmethod
    try:
        yield
    finally:
        del pipe.lora_state_dict


def _apply_loras(pipe, loras: list[dict[str, Any]], job: str) -> None:
    """Blend adapters onto the loaded pipeline.

    A LoRA is trained against one architecture's module names, so a mismatched
    one matches nothing. diffusers raises in that case; the error is reported
    rather than swallowed, because an adapter that silently did nothing is the
    hardest kind of "why does this look the same" to debug."""
    if not loras:
        return
    _peft_compat()
    names = []
    scales = []
    for i, l in enumerate(loras):
        path = l["path"]
        if not os.path.isabs(path):
            path = os.path.join(LORAS, path)
        if not os.path.exists(path):
            raise RuntimeError(f"adapter missing: {path}")
        name = f"lora{i}"
        log(job, f"applying {os.path.basename(path)} at {l.get('strength', 1.0)}")
        with _flat_clip_lora_keys(pipe):
            pipe.load_lora_weights(
                os.path.dirname(path), weight_name=os.path.basename(path),
                adapter_name=name,
            )
        names.append(name)
        scales.append(float(l.get("strength", 1.0)))
    setter = getattr(pipe, "set_adapters", None)
    if callable(setter):
        setter(names, adapter_weights=scales)


def load_pipeline(
    spec: dict[str, Any], path: str, job: str, force_offload: str = "", loras=None,
    no_quant: bool = False, quant_mode: str = "",
):
    global _current
    loras = loras or []
    # The adapter set is part of the identity: switching one on must reload.
    sig = ",".join(f"{l['path']}@{l.get('strength', 1.0)}" for l in loras)
    key = (
        f"{spec['id']}@{spec.get('singleFile') or path}"
        + (f"!{force_offload}" if force_offload else "")
        + (f"#{sig}" if sig else "")
        + ("%bf16" if no_quant else "")
        # A different quantisation is a different set of weights on the card,
        # so it is a different cache entry.
        + (f"%{quant_mode}" if quant_mode else "")
    )
    if _current is not None and _current.key == key:
        return _current.pipe
    # A diffusers model is about to plan against free VRAM; a warm ComfyUI
    # server would be invisible to that plan and make it wrong.
    if _stop_comfy():
        log(job, "stopped ComfyUI to make room")
    # Parked and asked for again: wake it instead of rebuilding it. The one
    # being displaced parks in ITS slot (they differ — that is what slots
    # mean), so the still-then-clip loop settles into two warm pipelines
    # swapping a pointer.
    for slot, held in list(_parked.items()):
        if held.key == key:
            del _parked[slot]
            _stash_or_unload()
            _current = held
            log(job, f"woke the parked {slot} pipeline — no reload ({_vram()})")
            return held.pipe
    # A different model: the previous one parks if its slot allows — a parked
    # video pipeline keeps only its own card, which an image render does not
    # measure against — and is torn down if not.
    _stash_or_unload()
    if FAKE:
        _current = Loaded(key, object())
        return _current.pipe

    import diffusers  # noqa: PLC0415

    t = torch()
    cls = getattr(diffusers, spec["pipeline"], None)
    if cls is None:
        raise RuntimeError(
            f"{spec['pipeline']} is missing from diffusers {diffusers.__version__}"
        )

    gpus = t.cuda.device_count() if t.cuda.is_available() else 0
    # For a checkpoint, the file itself is the whole model — and its largest
    # component, since nothing can be streamed in separately from one file.
    measured = spec.get("singleFile") or path
    # The same condition the quantisation itself is applied under, so the plan
    # is drawn against the arrangement that will really be built rather than
    # against the heaviest one imaginable.
    resident = _resident_estimate(measured, bool(gpus) and not no_quant)
    largest = float(_largest_component_bytes(measured)) or resident
    spec = {**spec, "_residentBytes": resident, "_largestBytes": largest}
    log(
        job,
        f"loading {spec['name']}: {_weights_bytes(path) / 1e9:.1f} GB on disk, "
        f"largest part {largest / 1e9:.1f} GB, {gpus} gpu(s) — {_vram()}",
    )

    single = spec.get("singleFile") or ""
    if single:
        # A checkpoint the user supplied: every weight is in that one file, so
        # there is no diffusers repo layout to read. `from_single_file` maps the
        # original layout onto the pipeline's modules; quantisation is not
        # applied here because the converted state dict is built before the
        # quantiser could see it.
        if not os.path.exists(single):
            raise RuntimeError(f"checkpoint is no longer on disk: {single}")
        # LTX-2 has its own builder: the checkpoints people download are
        # packaged for ComfyUI (float8 weights with separate scale tensors),
        # which `from_single_file` reads as if the float8 bytes were the
        # weights. See engine/ltx2.py — it unpacks them first, and assembles
        # the audio half the generic path knows nothing about.
        if spec.get("pipeline") == "LTX2ImageToVideoPipeline":
            # NOT named `ltx2`: LTX-2's own `model_index.json` declares its
            # connectors and vocoder as living in a library called `ltx2`, and
            # this directory is on sys.path — a module of that name here would
            # shadow the one diffusers goes looking for.
            import ltx2_adapter as _ltx2  # noqa: PLC0415

            # The prompt encoder is a companion download, so it is normally a
            # directory on this disk and the load never touches the network.
            # The repo id is the fallback for a machine where it is missing —
            # which then fails with a name, not a 404 on a path.
            # Loading is not one long moment, and saying "loading weights"
            # for ten minutes is the same as saying nothing. Every stage the
            # adapter announces becomes a progress frame, so the bar moves and
            # the text says which of the eight steps is running.
            stage = {"n": 0}
            steps_total = 8

            def note(msg: str) -> None:
                stage["n"] = min(steps_total, stage["n"] + 1)
                log(job, msg)
                emit({
                    "id": job, "ev": "progress", "phase": "load",
                    "step": stage["n"], "steps": steps_total, "message": msg,
                })

            support = spec.get("supportPath") or ""
            source = support if support and os.path.isdir(support) else (
                spec.get("configRepo") or "Lightricks/LTX-2"
            )
            if source == support:
                log(job, f"reading the prompt encoder from {support}")
            with _hub_online(job, spec.get("configRepo") or ""):
                pipe = _ltx2.load_ltx2(
                    single,
                    source,
                    job,
                    note,
                    t.bfloat16,
                    spec.get("gemmaPath") or "",
                    # A forced rung means offload hooks, and float8 does not
                    # survive their `.data` surgery — bfloat16 streams instead.
                    # CFG's doubled batch no longer blocks this: the resident
                    # denoiser splits it into two halves (see _split_cfg_batch),
                    # so quality mode fits where it measurably did not.
                    allow_fp8=not no_quant
                    and (not force_offload or _fp8_survives_offload()),
                    # The adapter set is baked into the quantised cache, so it
                    # is part of that cache's identity.
                    quant_sig=sig,
                )
            pipe.set_progress_bar_config(disable=True)
            # A cache hit arrives with the graft, the adapters and the
            # quantisation already in the weights — applying the LoRAs again
            # would double them.
            baked = getattr(
                getattr(pipe, "transformer", None), "_aipro_fp8_baked", False
            )
            if baked and loras:
                log(job, "adapters are baked into the cached float8 weights")
            if not baked:
                _apply_loras(pipe, loras, job)
            # Float8, applied AFTER the adapters and WITH them: the LoRAs are
            # fused into the base weights first, so they quantise as part of
            # the model — and stop costing their own matmuls every step. The
            # plan was made at build time; acting on it is deferred to here
            # precisely so this ordering holds.
            if getattr(getattr(pipe, "transformer", None), "_aipro_fp8_plan", False):
                if loras:
                    log(job, "fusing the adapters into the weights so they "
                             "quantise with the model")
                    pipe.fuse_lora()
                    pipe.unload_lora_weights()
                _ltx2.quantize_float8(
                    pipe.transformer, lambda m: log(job, m), "transformer",
                    force=True,
                )
                # The sizes placement plans against changed a moment ago.
                _ltx2.measure_pipe(pipe, lambda m: log(job, m))
                if getattr(pipe.transformer, "_aipro_fp8", False):
                    _ltx2.save_quantized(
                        pipe.transformer, single, source, sig,
                        lambda m: log(job, m),
                    )
            # Place against what was BUILT, not against the archive it came
            # from — see `_module_bytes` in the adapter.
            measured = {
                "_residentBytes": getattr(pipe, "_aipro_resident", 0)
                or float(spec.get("vramGB", 20)) * 1e9,
                "_largestBytes": getattr(pipe, "_aipro_largest", 0)
                or float(spec.get("vramGB", 20)) * 1e9,
            }
            # ONE device, components taking turns on it.
            #
            # The custom split — denoiser on one card, visitors on the other —
            # solved the memory problem and created a worse one: a float8
            # matmul got its weights from cuda:1 and its inputs from cuda:0
            # and refused, because nothing was moving tensors across the gap.
            # Making that correct means re-implementing what diffusers already
            # does properly, so this uses theirs: every component moves to ONE
            # card for its turn and back to RAM after. Only one is resident at
            # a time, so the 19 GB denoiser and the 12 GB encoder never meet,
            # and every tensor in a given forward pass is on the same device
            # because there is only one device in play.
            main = _emptiest_device(t)
            # Tiling is a memory fallback, NOT a default.
            #
            # It was switched on here unconditionally, and it costs picture:
            # the tiles OVERLAP and are blended — 512-wide tiles at a 448
            # stride in space, 16-frame windows at an 8-frame stride in time.
            # A blend of two overlapping windows is a cross-fade, so every
            # frame carried a ghost of its neighbours and fine detail averaged
            # away into something painterly. It was solving an allocation this
            # placement no longer makes, at the cost of the thing being made.
            #
            # The OOM ladder still turns it on if a decode genuinely will not
            # fit — a ghosted video beats no video, but only in that order.
            _enable_memory_savers(pipe, False)
            # Whole-component offload only works if the biggest component fits
            # in what this card is ALLOWED to use. `_emptiest_device` picks by
            # that allowance but does not check the fit, and diffusers' offload
            # knows nothing about the reserve — so on a card driving monitors
            # it will happily take the 8 GB the desktop was promised and freeze
            # it. Where the largest part does not fit, this drops to layer-by-
            # layer streaming, which is slower and stays small, rather than
            # taking memory that is not ours.
            largest = int(measured["_largestBytes"])
            room = _usable_free(t, main)
            if getattr(getattr(pipe, "transformer", None), "_aipro_fp8", False):
                # A float8 denoiser exists only to sit still: resident on the
                # roomiest card, with the encoder and VAEs visiting the OTHER
                # card one at a time. Offload hooks would shred its tensor
                # subclass, so the moment it cannot be placed resident is the
                # moment this load is wrong — said plainly rather than
                # rendered as noise.
                if gpus >= 2 and _shard_across(pipe, t, gpus, {**spec, **measured}):
                    # Order matters: the bridge is the inner wrapper, the CFG
                    # splitter the outer — each half is ferried and computed
                    # on its own, which is the whole point of splitting.
                    _bridge_devices(pipe.transformer, t)
                    _split_cfg_batch(pipe.transformer, t)
                    # The rung it is really on, so the OOM ladder does not
                    # offer it a shard it has already taken.
                    pipe._aipro_offload = "shard"
                    _current = Loaded(key, pipe, slot="video")
                    return pipe
                # Caught by run_with_oom_retry, which rebuilds bfloat16
                # streaming — matched on "float8 denoiser did not fit".
                raise RuntimeError(
                    "the float8 denoiser did not fit resident — the cards "
                    "cannot hold its weights and this clip's forward pass "
                    "at once. bfloat16 streaming takes over; AIPRO_MEDIA_LTX2_FP8=0 "
                    "skips float8 for good."
                )
            if force_offload == "sequential" or largest > room:
                log(
                    job,
                    f"LTX-2: largest component is {largest / 1e9:.0f} GB and "
                    f"cuda:{main} may only use {room / 1e9:.0f} GB — streaming "
                    "layer by layer instead, which is slower",
                )
                # Recorded so the OOM ladder knows there is nothing lighter
                # to fall back to and tiles the decode instead of re-placing.
                pipe._aipro_offload = "sequential"
                fn = getattr(pipe, "enable_sequential_cpu_offload", None)
                if callable(fn):
                    fn(device=f"cuda:{main}")
                else:
                    pipe.enable_model_cpu_offload(device=f"cuda:{main}")
            else:
                log(job, f"LTX-2: components take turns on cuda:{main}")
                pipe.enable_model_cpu_offload(device=f"cuda:{main}")
                pipe._aipro_offload = "model"
            # Parkable at every placement: an offloaded or streaming pipe
            # holds almost no VRAM while idle, and what parking saves is the
            # REBUILD — the unpack, the graft, the quantise.
            _current = Loaded(key, pipe, slot="video")
            return pipe

        log(job, f"loading checkpoint {os.path.basename(single)} via from_single_file")
        loader = getattr(cls, "from_single_file", None)
        if loader is None:
            raise RuntimeError(
                f"{spec['pipeline']} cannot be built from a single file in "
                f"diffusers {__import__('diffusers').__version__}"
            )
        config_repo = spec.get("configRepo") or ""
        kwargs = {"torch_dtype": t.bfloat16}
        if config_repo:
            kwargs["config"] = config_repo
        # A checkpoint is weights and nothing else — no model_index.json, no
        # scheduler, no tokenizer. Those come from the architecture's reference
        # repo, so this ONE call needs the hub even though every other load is
        # deliberately offline. It is a few hundred KB, and it is cached, so
        # the second load of that architecture is offline again.
        try:
            with _hub_online(job, config_repo):
                pipe = loader(single, **kwargs)
        except Exception as exc:
            if _is_missing_config(exc):
                raise RuntimeError(
                    f"could not read the pipeline layout for "
                    f"{spec.get('params') or 'this checkpoint'} from "
                    f"{config_repo or 'Hugging Face'}. A single-file checkpoint carries "
                    f"weights only, so the scheduler and tokenizer config — a few hundred "
                    f"KB — is fetched once and then cached. This machine could not reach "
                    f"huggingface.co. (underlying error: {exc})"
                ) from exc
            raise
    else:
        kwargs: dict[str, Any] = {"torch_dtype": t.bfloat16}
        qc = (
            _quant_config(["transformer", "text_encoder"], job, _quant_mode(quant_mode))
            if gpus and not no_quant
            else None
        )
        if qc is not None:
            kwargs["quantization_config"] = qc
        # A bitsandbytes model is placed AT LOAD or not at all.
        #
        # Its parameters are packed four-bit blobs with their scales attached,
        # and `.to(device)` cannot carry that: the loader builds the model on
        # the meta device and materialises it wherever `device_map` says, so
        # without one the parameters stay on meta and the first move raises
        # "Cannot copy out of meta tensor; no data!". Every other quantisation
        # here is placed afterwards by `_place`, which is why this is the one
        # that needs saying.
        #
        # `max_memory` carries the SAME per-card budget `_place` would have
        # applied, so the display reserve is still honoured — diffusers is
        # doing the placing, not deciding the policy.
        if _quant_mode(quant_mode) == "nf4" and gpus:
            # ONE card, and no `max_memory`.
            #
            # "balanced" looked like the better answer and is not: accelerate
            # sizes the model from its declared dtype, BEFORE quantisation, so
            # it measured Qwen-Image at its bfloat16 57 GB, decided the cards
            # could not hold it, and dispatched part to the CPU — which
            # bitsandbytes refuses outright ("Some modules are dispatched on
            # the CPU or the disk"). Measured, not reasoned: the load failed
            # and fell back to bfloat16, the opposite of what was asked for.
            #
            # A four-bit model is small by construction — that is the whole
            # point — so it goes on the roomiest card whole. If it genuinely
            # does not fit, the failure is a clean out-of-memory the ladder
            # below already knows what to do with.
            main = _emptiest_device(t)
            t.cuda.set_device(main)
            kwargs["device_map"] = "cuda"
            log(
                job,
                f"four-bit weights are placed by the loader on cuda:{main} "
                f"({_usable_free(t, main) / 1e9:.1f} GB usable)",
            )
        pipe = None
        try:
            pipe = cls.from_pretrained(path, **kwargs)
        except Exception as exc:  # quantised load failed — bf16 still works
            if qc is None:
                raise
            log(job, f"float8 load failed ({exc}); falling back to bf16")
            # The traceback pins the half-built model; reloading in here
            # would plan against a card it still fills.
            exc.__traceback__ = exc.__cause__ = exc.__context__ = None
        if pipe is None:
            import gc  # noqa: PLC0415

            gc.collect()
            if t.cuda.is_available():
                t.cuda.empty_cache()
            pipe = cls.from_pretrained(path, torch_dtype=t.bfloat16)

    pipe.set_progress_bar_config(disable=True)
    _apply_loras(pipe, loras, job)
    # Already on the cards, by the loader — moving it again is the error this
    # whole branch exists to avoid.
    if getattr(pipe, "hf_device_map", None) and _quant_mode(quant_mode) == "nf4":
        pipe._aipro_offload = "resident"
        _mode(pipe, "vram", "placed by device_map")
        # The savers `_place` would have switched on. Skipping placement is
        # not a reason to skip these: the weights are small at four bits, but
        # the DECODE is one large allocation on top of them, and it is what
        # ran out — after a full thirty-step sample had already succeeded.
        # Measured on Qwen-Image: 6.2 GB free at the decode, out of memory,
        # and the whole run repeated to find out.
        _enable_memory_savers(
            pipe,
            spec.get("kind") == "i2v" or spec.get("maxPixels", 0) > 1_000_000,
        )
        log(job, f"four-bit weights placed, decode tiled — {_vram()}")
    else:
        _place(pipe, gpus, spec, force_offload)
    # A still generator parks only when it sits WHOLE on a card: hookless, so
    # waking it is a pointer swap, and small, so the video pipeline's visitors
    # still fit around it. Offloaded image pipes are torn down as before.
    parkable_image = (
        spec.get("kind") == "t2i"
        and getattr(pipe, "_aipro_offload", "") == "resident"
    )
    _current = Loaded(key, pipe, slot="image" if parkable_image else "")
    return pipe


@contextlib.contextmanager
def _hub_online(job: str, repo: str):
    """Let ONE call reach the hub, then put the wall back.

    Setting `HF_HUB_OFFLINE` here is not enough, and that is the whole trap:
    huggingface_hub reads it into module-level constants the moment it is
    imported — long before any pipeline class exists — so the environment
    variable this changes is read by nobody. What the code actually consults is
    the captured constant, in whichever modules captured it. Every one of them
    is flipped for the duration and restored afterwards, so the worker goes
    back to being unable to fetch anything the app did not ask for."""
    saved_env = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "0"
    patched: list[tuple[Any, str, Any]] = []
    for name, mod in list(sys.modules.items()):
        if not name.startswith(("huggingface_hub", "transformers", "diffusers")):
            continue
        for attr in ("HF_HUB_OFFLINE", "OFFLINE_MODE_IS_ENABLED"):
            try:
                value = getattr(mod, attr, None)
            except Exception:
                continue
            if isinstance(value, bool) and value:
                patched.append((mod, attr, value))
                try:
                    setattr(mod, attr, False)
                except Exception:
                    patched.pop()
    if repo:
        log(job, f"reading the pipeline layout from {repo} (cached after this)")
    try:
        yield
    finally:
        for mod, attr, value in patched:
            try:
                setattr(mod, attr, value)
            except Exception:
                pass
        if saved_env is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = saved_env


def _is_missing_config(exc: BaseException) -> bool:
    """The hub could not answer for the config a single-file load needs —
    offline, or the repo is gated. Both mean the same thing to the user."""
    name = exc.__class__.__name__
    text = str(exc).lower()
    return (
        "localentrynotfound" in name.lower()
        or "offlinemode" in name.lower()
        or "hf_hub_offline" in text
        or "cannot find an appropriate cached snapshot" in text
        or ("connection" in text and "huggingface" in text)
    )


def is_oom(exc: BaseException) -> bool:
    if exc.__class__.__name__ == "OutOfMemoryError":
        return True
    return "out of memory" in str(exc).lower()


def is_placement_bug(exc: BaseException) -> bool:
    """A forward pass that mixed devices.

    Not a model error and not the user's: it means the placement put two
    tensors that meet in raw math on different cards. Recoverable exactly the
    way an OOM is — every lighter rung runs on ONE execution device, where a
    device mismatch cannot exist. Treating it as fatal made a render die for
    a bug the very next rung was immune to; the user's requirement is right:
    the second attempt must work, whatever the first one hit.
    """
    return "all tensors to be on the same device" in str(exc)


def recoverable(exc: BaseException) -> bool:
    """What the retry ladder is allowed to absorb. Everything else raises."""
    return is_oom(exc) or is_placement_bug(exc)


def _why(exc: BaseException | None) -> str:
    """The failure, named honestly in the retry log."""
    if exc is not None and is_placement_bug(exc):
        return "a cross-device placement defect"
    return "out of memory"


def _oom_advice(spec: dict[str, Any], t) -> str:
    """The sentence a run that cannot fit deserves, instead of a raw CUDA dump.

    Reached only below the lightest placement: the weights are already off
    the cards and the decode is already tiled, so what ran out is the forward
    pass itself — and a step's own tensors cannot be offloaded. That makes
    this the one out-of-memory that is not the loader's to solve, and the
    message says whose it is: the clip's.
    """
    clip = spec.get("_clip") or {}
    need = _activation_reserve(spec)
    best = 0
    if t.cuda.is_available():
        best = max(
            (_usable_free(t, i) for i in range(t.cuda.device_count())),
            default=0,
        )
    what = (
        f"{clip.get('width')}x{clip.get('height')} at {clip.get('frames')} frames"
        if clip else "this input"
    )
    return (
        f"out of memory below the lightest placement: one denoising step "
        f"over {what} holds about {need / 1e9:.0f} GB of working tensors and "
        f"the roomiest card offers {best / 1e9:.0f} GB. Weights already "
        f"stream from RAM — the step's own tensors cannot. Fewer frames or "
        f"a smaller size is the fix."
    )


# Model key -> the smallest pass its float8 denoiser was refused for.
_FP8_MISFIT: dict[str, int] = {}


def run_with_oom_retry(
    spec: dict[str, Any], path: str, job: str, call, loras=None, no_quant: bool = False,
    quant_mode: str = "",
):
    """Run `call(pipe)`; if the GPU runs out, MOVE the model rather than rebuild it.

    This used to unload and load again per rung. For a repo that is three
    files that is a pause; for a 29 GB single-file checkpoint it is three to
    five minutes of unpacking repeated per attempt, which is how one failed
    render turned into fifteen minutes of the same eight loading messages
    scrolling past three times.

    Nothing about the model changes between rungs — only where its weights
    sit. So the pipeline is built once and re-placed, which costs a few
    seconds and leaves the cache intact.

    One rule shapes the whole function: NO recovery happens inside an
    `except` block. An exception's traceback holds every frame of the failed
    forward pass, and those frames hold its activations — measured on a real
    run: 23 GB still resident on a card AFTER `unload()`, because "unloaded"
    cannot free what the traceback still references. The rebuild then planned
    against a card that looked full, landed on the display card, and died
    for a reason that was no longer true. So every handler here only scrubs
    the traceback and records what happened; the recovery runs after the
    block has closed and the frames are free.
    """
    global _current
    t = torch()
    gpus = t.cuda.device_count() if t.cuda.is_available() else 0
    # The arrangement to fall back to when float8 cannot be placed: a second
    # card before host memory, always. Splitting costs one activation handover
    # per step; streaming costs every weight of every layer, every step.
    lightest = "shard" if gpus >= 2 else "sequential"

    def scrubbed(exc: BaseException) -> BaseException:
        """The exception without its tensor-pinning references."""
        exc.__traceback__ = None
        exc.__cause__ = None
        exc.__context__ = None
        return exc

    def swept():
        """Collect what the scrubbed traceback just released."""
        import gc  # noqa: PLC0415

        gc.collect()
        if t.cuda.is_available():
            t.cuda.empty_cache()

    # The float8 arrangement can refuse at PLAN time now — the cards cannot
    # hold its weights and this clip's forward pass together. Cheaper to hear
    # that here than to spend a sampling run discovering it.
    # Remembered per model: a clip at least as big as one float8 was refused
    # for goes straight to the bfloat16 build — warm from last time — instead
    # of parking it to fail float8 again and rebuild it.
    need = _activation_reserve(spec)
    fit_key = f"{spec['id']}@{path}#{[(l['path'], l.get('strength', 1.0)) for l in loras or []]}%{quant_mode}"
    remembered = not no_quant and need >= _FP8_MISFIT.get(fit_key, math.inf)
    pipe = None
    if not remembered:
        try:
            pipe = load_pipeline(
                spec, path, job, loras=loras, no_quant=no_quant,
                quant_mode=quant_mode,
            )
        except RuntimeError as exc:
            if "float8 denoiser did not fit" not in str(exc):
                raise
            scrubbed(exc)
            _FP8_MISFIT[fit_key] = need
    if pipe is None:
        if remembered:
            log(job, "float8 cannot hold a pass this size — going straight to bfloat16")
            # This model's float8 build is of no use to this clip: freed, not
            # parked, so the bfloat16 plan sees the card it will actually get.
            mine = f"{spec['id']}@"
            if _current is not None and _current.key.startswith(mine) and "%bf16" not in _current.key:
                held, _current = _current, None
                if not FAKE:
                    _release(held.pipe)
            for slot, held in list(_parked.items()):
                if held.key.startswith(mine) and "%bf16" not in held.key:
                    del _parked[slot]
                    if not FAKE:
                        _release(held.pipe)
        else:
            log(job, "the float8 arrangement cannot hold this clip's pass — "
                     f"building bfloat16 across {'both cards' if gpus >= 2 else 'the card'} "
                     "before any step is spent")
            _drop_parked(job)
            swept()
        pipe = load_pipeline(
            spec, path, job, force_offload=lightest, loras=loras,
            no_quant=True,
        )

    oom: BaseException | None = None
    try:
        return call(pipe)
    except Exception as exc:
        if not recoverable(exc):
            raise
        oom = scrubbed(exc)
    swept()
    # Parked pipelines are a warm-swap nicety; the memory they hold is what
    # every rung below is about to plan against. See `_parked`.
    _drop_parked(job)

    if (
        getattr(getattr(pipe, "transformer", None), "_aipro_fp8", False)
        and not _fp8_survives_offload()
    ):
        # On a stack where the hooks shred a torchao tensor, a float8 pipe
        # cannot be re-placed: every lighter rung is an offload hook. Rebuild
        # in bfloat16 at the lightest arrangement instead — the prebuilt cache
        # makes that seconds, and it is the one that always fits.
        #
        # Where the hooks are safe (measured, see `_fp8_survives_offload`) this
        # is skipped entirely and the normal ladder re-places the float8 pipe,
        # which is half the weights on every rung below resident.
        log(job, f"{_why(oom)} ({_vram()}) with the float8 denoiser — "
                 f"rebuilding in bfloat16 "
                 f"{'across both cards' if gpus >= 2 else 'streaming'}")
        # The failed pipe's 19 GB stays on the card for as long as any
        # reference lives; this frame holds one. Dropped before the
        # rebuild so the new placement plans against a card that is
        # actually empty.
        pipe = None
        unload()
        swept()
        pipe = load_pipeline(
            spec, path, job, force_offload=lightest, loras=loras,
            no_quant=True,
        )
        try:
            return call(pipe)
        except Exception as exc:
            if not recoverable(exc):
                raise
            oom = scrubbed(exc)
        swept()
        # Streaming is the lightest the weights go; the decode tile is the
        # one lever left before the honest refusal.
        log(job, f"{_why(oom)} ({_vram()}) while streaming — "
                 "retrying with the decode tiled")
        pipe._aipro_force_tile = True
        t.cuda.empty_cache()
        try:
            return call(pipe)
        except Exception as exc:
            if not recoverable(exc):
                raise
            oom = scrubbed(exc)
        swept()
        if not is_oom(oom):
            unload()
            raise oom
        return _run_on_host(pipe, spec, job, call)
    # The measured footprint travels with the pipeline, so a re-place
    # decides on the same truth the first placement did.
    placed = {**spec}
    for key, attr in (("_residentBytes", "_aipro_resident"),
                      ("_largestBytes", "_aipro_largest")):
        if getattr(pipe, attr, 0):
            placed[key] = getattr(pipe, attr)
    # Only rungs LIGHTER than the one that just failed.
    #
    # This used to walk ("model", "sequential") from the top every time,
    # so a pipeline already placed at `sequential` — nothing streams
    # smaller — was retried at `model`, which holds a whole component on
    # the card at once. The retry was heavier than the attempt it was
    # recovering from, and cost a second full sampling run to find out.
    # Sharding sits between "one card" and anything that touches host memory:
    # the whole point of a second card is that it is used before RAM is.
    rungs = (
        ["resident"] + (["shard"] if gpus >= 2 else []) + ["model", "sequential"]
    )
    try:
        below = rungs.index(getattr(pipe, "_aipro_offload", "resident")) + 1
    except ValueError:
        below = 1
    # A model the loader placed cannot be re-placed: its four-bit parameters
    # do not survive a move (see the `device_map` branch in `load_pipeline`).
    # The placement rungs are therefore not available to it, and the levers
    # that remain — tile the decode, then the host — are the ones below.
    if getattr(pipe, "hf_device_map", None):
        log(job, f"{_why(oom)} ({_vram()}) — four-bit weights cannot be "
                 "moved once placed; tiling the decode instead")
        ladder = []
    else:
        ladder = rungs[below:]
    if not ladder:
        # Already as light as placement goes, so the weights are not what
        # ran out — the activations are. Moving them again would change
        # nothing; the one lever left is to tile the decode.
        log(job, f"{_why(oom)} ({_vram()}) at the lightest placement — "
                 "retrying with the decode tiled")
        pipe._aipro_force_tile = True
        t.cuda.empty_cache()
        try:
            return call(pipe)
        except Exception as exc:
            if not recoverable(exc):
                raise
            oom = scrubbed(exc)
        swept()
        if not is_oom(oom):
            unload()
            raise oom
        return _run_on_host(pipe, placed, job, call)
    for level in ladder:
        log(job, f"{_why(oom)} ({_vram()}); moving to {level} offload — no reload")
        try:
            pipe.to("cpu")
        except Exception:
            pass
        t.cuda.empty_cache()
        stumbled = None
        try:
            _place(pipe, gpus, placed, level)
        except Exception as inner:
            if not recoverable(inner):
                raise
            stumbled = scrubbed(inner)
        if stumbled is not None:
            swept()
            continue
        try:
            return call(pipe)
        except Exception as inner:
            if not recoverable(inner):
                raise
            oom = scrubbed(inner)
        swept()
    # Every GPU rung failed. Running out of VRAM is not a reason to refuse a
    # render — it is a reason to stop using VRAM. The host has the weights
    # already (that is what streaming means), so the last rung is to compute
    # there too.
    if not is_oom(oom):
        unload()
        raise oom
    try:
        return _run_on_host(pipe, placed, job, call)
    except RuntimeError as exc:
        # The host cannot hold it either — now it is a real refusal, and the
        # advice about what to change is worth more than the traceback.
        scrubbed(exc)
        unload()
        raise RuntimeError(f"{exc}\n{_oom_advice(placed, t)}") from oom


# What the machine keeps for itself when the weights move into host memory.
# The same 8 GB the display card is guarded with, for the same reason: an app
# that takes the last byte does not "use the machine fully", it stops the
# machine — and a swapping host is slower than the GPU it was avoiding.
HOST_RESERVE_BYTES = 8 * 1024**3
# Same reasoning as the display reserve, for the same reason: 8 GB held back
# on a 64 GB workstation is prudent, and on a 16 GB laptop it is half the
# machine. Whichever is smaller.
HOST_RESERVE_SHARE = 0.25


def _host_free() -> int:
    """Bytes of system RAM this app may use, after the reserve."""
    try:
        size = os.sysconf("SC_PAGE_SIZE")
        total = os.sysconf("SC_PHYS_PAGES") * size
        available = os.sysconf("SC_AVPHYS_PAGES") * size
        reserve = min(HOST_RESERVE_BYTES, int(total * HOST_RESERVE_SHARE))
        return max(0, available - reserve)
    except Exception:
        return 0


def _run_on_host(pipe, spec: dict[str, Any], job: str, call):
    """The last rung: no card at all.

    Every GPU arrangement has been tried and none of them fit, so the choice
    is between a picture that takes a very long time and no picture. This app
    takes the picture — that is what the rung is for — but it says what it is
    doing first, because "slower" here is one to two ORDERS of magnitude, and
    a user who would rather drop the resolution deserves the chance to stop it
    rather than discovering it an hour later.

    It is still refused when the host cannot hold the weights either: swapping
    a 26 GB transformer through a page file is not a slow render, it is a
    machine that stops answering.
    """
    need = int(spec.get("_residentBytes") or float(spec.get("vramGB", 20)) * 1e9)
    free = _host_free()
    if free and need > free:
        raise RuntimeError(
            f"this needs about {need / 1e9:.0f} GB and the machine has "
            f"{free / 1e9:.0f} GB of RAM to spare — lower the resolution or "
            f"shorten the clip"
        )
    log(job, "no GPU arrangement fits — running on the CPU. This is correct "
             "and very slow; a lower resolution or a shorter clip is the "
             "faster answer.")
    unload_others = getattr(pipe, "reset_device_map", None)
    if callable(unload_others):
        try:
            pipe.reset_device_map()
        except Exception:
            pass
    pipe.to("cpu")
    _mode(pipe, "ram", "cpu only")
    return call(pipe)


def _vram() -> str:
    """Free/total on every visible card — the first thing to know after an OOM."""
    try:
        t = torch()
        if not t.cuda.is_available():
            return "no cuda"
        parts = []
        for i in range(t.cuda.device_count()):
            free, total = t.cuda.mem_get_info(i)
            parts.append(f"cuda:{i} {free / 1e9:.1f}/{total / 1e9:.1f} GB free")
        return ", ".join(parts)
    except Exception:
        return "unknown"


def unload(include_lipsync: bool = True) -> None:
    """Give every byte back.

    Dropping the reference is not enough: `enable_model_cpu_offload` installs
    accelerate hooks that keep the last-used submodule resident, so a pipeline
    that looks unloaded can still be holding gigabytes. `maybe_free_model_hooks`
    is the documented teardown, and the collect/empty/synchronise sequence is
    what actually returns the allocator's pages to the driver."""
    global _current
    # ComfyUI is a third holder, in its own process: ending it is the teardown.
    if _stop_comfy():
        log("engine", "stopped ComfyUI")
    # The lip-sync stack is a second cache with its own 27 GB in it. It has to
    # go too, or switching back to an image model finds the card already full —
    # except when the caller is the lip-sync path itself, which is about to use
    # exactly those weights and would otherwise reload them every single run.
    if include_lipsync and "echomimic" in sys.modules:
        released = sys.modules["echomimic"].release()
        if released:
            log("engine", "released the lip-sync models")
    # Speech models are a third cache; a full unload asks for those bytes too.
    if _speech_cache:
        _speech_cache.clear()
        log("engine", "released the speech models")
    # Parked pipelines go too. Parking is a warm-swap optimisation for the
    # happy path; every caller of a FULL unload — an error, the OOM ladder, a
    # shutdown — is asking for the memory back, all of it.
    parked = [held.pipe for held in _parked.values()]
    _parked.clear()
    if _current is None and not parked:
        # Nothing held, but a failed run's freed tensors may still sit in the
        # allocator's cache: give those pages back too.
        if not FAKE:
            _release(None)
        return
    pipe = _current.pipe if _current is not None else None
    _current = None
    if FAKE:
        return
    for stale in parked:
        _release(stale)
    if pipe is not None:
        _release(pipe)
    log("engine", f"unloaded — {_vram()}")


def _drop_parked(job: str) -> None:
    """Give back the parked pipelines, keeping the current one.

    What a run that has just come up short on memory needs first: a parked
    image model sitting resident on a card is exactly the room the retry is
    looking for, and re-placing the current pipeline around it pushes that
    pipeline down a rung for no reason."""
    if not _parked:
        return
    stale = [held.pipe for held in _parked.values()]
    _parked.clear()
    if FAKE:
        return
    for pipe in stale:
        _release(pipe)
    log(job, f"released the parked pipeline to make room — {_vram()}")


def _make_room(need: int, job: str) -> None:
    """Free only what a small visitor needs — a voice, the soundtrack model.

    Both used to unload everything first, so every clip with a spoken line or
    a soundtrack rebuilt its video pipeline on the next run: minutes of
    loading to make room for one or two gigabytes that were usually already
    free. Now the cheapest release that makes room wins — nothing, then the
    parked pipelines, then everything — measured live, like every placement.
    """
    if FAKE:
        return
    t = torch()
    if not t.cuda.is_available():
        return

    def roomy() -> bool:
        return max(_usable_free(t, i) for i in range(t.cuda.device_count())) >= need

    if roomy():
        return
    _drop_parked(job)
    if not roomy():
        unload()


# What the visitors `_make_room` admits need on a card, weights and working
# memory together, with margin: Chatterbox is ~4 GB resident, XTTS ~2, MMS
# well under one; MMAudio in bfloat16 is ~4 GB with its CLIP and Synchformer.
SPEECH_ROOM_BYTES = 6 * 1024**3
SOUNDTRACK_ROOM_BYTES = 8 * 1024**3


def _release(pipe) -> None:
    """Tear one pipeline down and give its bytes back."""
    try:
        import gc  # noqa: PLC0415

        free_hooks = getattr(pipe, "maybe_free_model_hooks", None)
        if callable(free_hooks):
            free_hooks()
        # Explicitly walk the components back to host memory. Dropping the
        # reference SHOULD be enough, but a traceback, a closure or one of
        # accelerate's registries can outlive the pipeline — and a stray
        # reference to a text encoder is 10 GB that never comes back. Moving
        # first makes the release independent of who still points at it.
        components = getattr(pipe, "components", None) or {}
        for name in list(components):
            comp = components.get(name)
            mover = getattr(comp, "to", None)
            if callable(mover):
                try:
                    mover("cpu")
                except Exception:
                    pass
            try:
                setattr(pipe, name, None)
            except Exception:
                pass
        del pipe
        gc.collect()
        t = torch()
        if t.cuda.is_available():
            t.cuda.synchronize()
            t.cuda.empty_cache()
            t.cuda.ipc_collect()
            t.cuda.reset_peak_memory_stats()
    except Exception:
        pass


# --------------------------------------------------------------------------
# helpers


# Pause is a file, not a message.
#
# The worker reads stdin only BETWEEN jobs — during a render it is inside a
# sampler loop and nothing on that channel can reach it. A flag on disk can:
# the step callback already runs once per step, in the worker, and checking for
# a file there costs a stat. Removing the file resumes.
#
# It pauses BETWEEN steps rather than mid-step, so the model is never left
# half-way through a denoising update and the card keeps its weights — which is
# the whole difference between pausing and stopping.
PAUSE_FLAG = os.path.join(HOME, "paused")


def _await_resume(job: str) -> None:
    if not os.path.exists(PAUSE_FLAG):
        return
    log(job, "paused — weights stay resident, the run continues where it left off")
    while os.path.exists(PAUSE_FLAG):
        time.sleep(0.25)
    log(job, "resumed")


class NaNLatents(RuntimeError):
    """The sampler is producing NaN — caught early, on purpose.

    A float8 arrangement that overflows does it on the FIRST step: the latents
    are already not finite, every step after it is arithmetic on NaN, and the
    frame at the end is uniform grey. Waiting for that frame costs a full
    sampling run to learn something visible in the first second.
    """


def progress_cb(job: str, phase: str, steps: int, offset: int = 0, total: int | None = None):
    total = steps if total is None else total
    # Only the first steps are checked. NaN does not appear late — it appears
    # immediately and propagates — so a check on every step would be paying
    # thirty times for an answer the first one already gave.
    watch_until = 2

    def cb(_pipe, step: int, _timestep, kw):
        _await_resume(job)
        if step < watch_until:
            latents = kw.get("latents") if isinstance(kw, dict) else None
            try:
                if latents is not None and not torch().isfinite(latents).all():
                    raise NaNLatents(
                        f"latents are not finite after step {step + 1}"
                    )
            except NaNLatents:
                raise
            except Exception:
                pass  # a pipeline that hands back something else is not a fault
        emit(
            {
                "id": job,
                "ev": "progress",
                "phase": phase,
                "step": offset + step + 1,
                "steps": total,
                # Where the work is happening, from the pipeline that is
                # doing it (see `_mode`). Carried on every step because a run
                # can change rung mid-flight, and a label that only reported
                # the first placement would be wrong exactly when it matters.
                "mode": getattr(_pipe, "_aipro_mode", ""),
                "modeDetail": getattr(_pipe, "_aipro_mode_detail", ""),
            }
        )
        return kw

    return cb


def fake_image(width: int, height: int, seed: int):
    from PIL import Image  # noqa: PLC0415

    img = Image.new("RGB", (width, height))
    px = img.load()
    for y in range(height):
        for x in range(0, width, 4):
            v = (x * 7 + y * 13 + seed) % 256
            for dx in range(min(4, width - x)):
                px[x + dx, y] = (v, (v * 3) % 256, (v * 5) % 256)
    return img


# Models that produce a NaN under dynamic float8, learned the expensive way.
#
# Qwen-Image does, reliably, on this machine: every render spent a full pass
# and a reload discovering it again. The fallback works — weight-only float8
# renders and stays resident — but arriving at it should not cost a wasted
# sampling run each time. Remembered on disk, because the fact survives a
# restart and so should the knowledge.
_FP8_UNSTABLE_PATH = os.path.join(HOME, "cache", "fp8-unstable.json")


def _fp8_unstable(model_id: str) -> bool:
    """Whether this model is already known to blank under dynamic float8."""
    try:
        with open(_FP8_UNSTABLE_PATH) as fh:
            return model_id in json.load(fh)
    except Exception:
        return False


def _note_fp8_unstable(model_id: str, job: str) -> None:
    """Remember it, so the next render starts where this one ended up."""
    try:
        # An unreadable file (a torn write, hand-edited) starts over rather
        # than aborting: raising here used to make it unwritable for good, so
        # the lesson was never remembered again.
        try:
            with open(_FP8_UNSTABLE_PATH) as fh:
                known = json.load(fh)
            if not isinstance(known, list):
                known = []
        except (OSError, ValueError):
            known = []
        if model_id in known:
            return
        known.append(model_id)
        os.makedirs(os.path.dirname(_FP8_UNSTABLE_PATH), exist_ok=True)
        tmp = f"{_FP8_UNSTABLE_PATH}.part"
        with open(tmp, "w") as fh:
            json.dump(known, fh)
        os.replace(tmp, _FP8_UNSTABLE_PATH)
        log(job, f"remembered: {model_id} needs float8 weights only — later "
                 "renders skip the pass that finds this out")
    except Exception:
        pass


BLANK_MESSAGE = (
    "the model returned a blank frame. Nothing in this app filters, censors or "
    "rejects a prompt — a uniform frame is a numerical failure inside the model "
    "(NaN latents, usually from float8 quantisation, a bad adapter, or a VAE "
    "overflow). Try another model, or turn the adapters off."
)


def _is_blank(img) -> bool:
    """True when every pixel is the same — the shape a NaN render comes out as.

    Cheap (one pass over a greyscale copy) and safe: a real still, however dark
    or flat, still varies by more than one level somewhere."""
    lo, hi = img.convert("L").getextrema()
    return hi - lo < 2


# Share of a frame that must be clearly see-through (alpha < 128) before an
# RGBA render is kept as RGBA. Qwen-Image 2.1 writes an alpha channel on every
# image; on an ordinary photo ~1% of pixels come back at 182-254 — noise that
# viewers draw as checkerboard specks. A sticker is tens of percent clear.
REAL_ALPHA_SHARE = 0.02


def settle_alpha(img):
    """Keep alpha only where the image is really transparent; otherwise the
    plain RGB underneath, which is the picture the model drew."""
    if img.mode != "RGBA":
        return img
    hist = img.getchannel("A").histogram()
    clear = sum(hist[:128]) / max(1, img.width * img.height)
    return img if clear >= REAL_ALPHA_SHARE else img.convert("RGB")


def flat_rgb(img):
    """RGB for a model that reads three channels. A still with alpha — Qwen-
    Image 2.1 renders RGBA, and an uploaded PNG may carry one — is laid on
    white first: `convert("RGB")` alone keeps whatever colour sits under a
    fully transparent pixel, which is undefined and often noise."""
    from PIL import Image  # noqa: PLC0415

    if img.mode in ("RGBA", "LA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        base = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(base, rgba).convert("RGB")
    return img.convert("RGB")


def lanczos(img, width: int, height: int):
    from PIL import Image  # noqa: PLC0415

    if img.size == (width, height):
        return img
    return img.resize((width, height), Image.LANCZOS)


def ffmpeg_exe() -> str:
    import imageio_ffmpeg  # noqa: PLC0415

    return imageio_ffmpeg.get_ffmpeg_exe()


def write_video(frames: list, fps: float, out: str, audio_wav: str | None) -> None:
    import imageio_ffmpeg  # noqa: PLC0415

    width, height = frames[0].size
    silent = out if audio_wav is None else out + ".silent.mp4"
    writer = imageio_ffmpeg.write_frames(
        silent,
        (width, height),
        fps=fps,
        codec="libx264",
        quality=None,
        # imageio's default (16) rescales to the next multiple of 16 — 1080p
        # left as 1920x1088, stretched. 4:2:0 needs only even sides, and every
        # delivered size is even already (core/geometry.ts).
        macro_block_size=2,
        # 4:2:0 is imageio's `pix_fmt_out` default; repeating it here warned.
        output_params=["-crf", "18", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for f in frames:
            writer.send(f.convert("RGB").tobytes())
    finally:
        writer.close()

    if audio_wav is None:
        return
    cmd = [
        ffmpeg_exe(), "-y", "-loglevel", "error",
        "-i", silent, "-i", audio_wav,
        # No `-shortest`: the mix is already the clip's exact length (see
        # mix_tracks), and AAC ends on a 1024-sample block, so `-shortest`
        # trimmed the picture by a frame or two to match it.
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart", out,
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    finally:
        # A failed mux used to leave the silent intermediate behind — a
        # full-size video nobody tracks, one per failed run.
        with contextlib.suppress(OSError):
            os.unlink(silent)


_speech_cache: dict[str, Any] = {}


def _preload_nvidia_libs() -> None:
    """torchcodec (which coqui-tts needs from torch 2.9) links NVIDIA's NPP
    libraries but does not preload them, and torch only preloads what torch
    itself needs. Without this the import dies on an undefined NPP symbol."""
    import ctypes  # noqa: PLC0415
    import glob  # noqa: PLC0415

    t = torch()
    site = os.path.dirname(os.path.dirname(t.__file__))
    for lib in glob.glob(os.path.join(site, "nvidia/*/lib/*.so*")):
        try:
            ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _speak_kokoro(text: str, model: dict[str, Any], job: str, rate: int, speed: float):
    import numpy as np  # noqa: PLC0415
    import torch as _t  # noqa: PLC0415
    from kokoro import KModel, KPipeline  # noqa: PLC0415

    root = model["path"]
    code = model.get("code") or "a"
    key = f"kokoro:{code}"
    if key not in _speech_cache:
        log(job, "loading voice model")
        kmodel = KModel(
            repo_id=model["repo"],
            config=os.path.join(root, "config.json"),
            model=os.path.join(root, "kokoro-v1_0.pth"),
        ).eval()
        _speech_cache[key] = KPipeline(lang_code=code, repo_id=model["repo"], model=kmodel)
    pipe = _speech_cache[key]

    voice_path = os.path.join(root, "voices", f"{model['handle']}.pt")
    if not os.path.exists(voice_path):
        raise RuntimeError(f"voice {model['handle']} is not downloaded")
    tensor = _t.load(voice_path, weights_only=True)

    gap = np.zeros(int(rate * 0.18), dtype=np.float32)
    pieces: list = []
    for chunk in pipe(text, voice=tensor, speed=speed):
        if chunk.audio is None:
            continue
        if pieces:
            pieces.append(gap)
        pieces.append(chunk.audio.numpy().astype(np.float32))
    if not pieces:
        raise RuntimeError("the dialogue produced no audio")
    return np.concatenate(pieces), rate


XTTS_DEFAULT_SPEAKER = "Ana Florence"


def _speak_xtts(text: str, model: dict[str, Any], job: str, speed: float):
    """XTTS v2 — the only engine here that speaks Czech."""
    import numpy as np  # noqa: PLC0415

    _preload_nvidia_libs()
    # CPML is a non-commercial licence with an agreement step. The app asks the
    # user before downloading the model; this only records the answer.
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    # coqui-tts 0.27.5 (the last release) imports a helper transformers 5
    # removed; off Apple silicon it was exactly `torch.isin`.
    import transformers.pytorch_utils as _pu  # noqa: PLC0415

    if not hasattr(_pu, "isin_mps_friendly"):
        _pu.isin_mps_friendly = torch().isin
    from TTS.api import TTS as CoquiTTS  # noqa: PLC0415

    t = torch()
    if "xtts" not in _speech_cache:
        log(job, "loading XTTS")
        api = CoquiTTS(model_path=model["path"], config_path=os.path.join(model["path"], "config.json"))
        api.to(f"cuda:{_emptiest_device(t)}" if t.cuda.is_available() else "cpu")
        _speech_cache["xtts"] = api
    api = _speech_cache["xtts"]
    # A recording to imitate, a speaker it has, or its default for any other
    # name (another engine's voice).
    handle = model.get("handle") or ""
    if os.path.isfile(handle):
        who = {"speaker_wav": handle}
    else:
        named = handle in (getattr(api, "speakers", None) or [])
        who = {"speaker": handle if named else XTTS_DEFAULT_SPEAKER}
    wave = api.tts(
        text=text,
        language=model.get("code") or "en",
        speed=speed,
        **who,
    )
    return np.asarray(wave, dtype="float32"), 24000


def _chatterbox(model: dict[str, Any], job: str):
    """Chatterbox Multilingual V3, loaded once from the downloaded directory —
    never the hub."""
    t = torch()
    if "chatterbox" not in _speech_cache:
        log(job, "loading Chatterbox")
        # Its tokenizer builds a Chinese word segmenter for EVERY language, and
        # that fetches a 34 MB model into ~/.pkuseg on first use. Kept in the
        # app's cache instead, and made non-fatal: offline, only Chinese loses
        # its segmentation rather than every language failing to load.
        os.environ.setdefault(
            "PKUSEG_HOME", os.path.join(HOME, "cache", "pkuseg")
        )
        from chatterbox.models.tokenizers import tokenizer as _cbt  # noqa: PLC0415
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # noqa: PLC0415

        real_init = _cbt.ChineseCangjieConverter._init_segmenter

        def tolerant(self, _real=real_init):
            try:
                _real(self)
            except Exception as exc:
                log(job, f"Chinese segmenter unavailable ({type(exc).__name__}) — "
                         "Chinese lines are spoken unsegmented")
                self.segmenter = None

        _cbt.ChineseCangjieConverter._init_segmenter = tolerant

        device = f"cuda:{_emptiest_device(t)}" if t.cuda.is_available() else "cpu"
        _speech_cache["chatterbox"] = ChatterboxMultilingualTTS.from_local(
            model["path"], device, t3_model="t3_mtl23ls_v3.safetensors"
        )
    return _speech_cache["chatterbox"]


def _speak_chatterbox(text: str, model: dict[str, Any], job: str):
    """Chatterbox, spoken at its natural pace; `generate_speech` corrects
    the pace."""
    import numpy as np  # noqa: PLC0415

    t = torch()
    tts = _chatterbox(model, job)
    with t.inference_mode():
        # It has one voice of its own; a recording given is imitated instead.
        clone = model.get("handle") or ""
        wave = tts.generate(
            text,
            language_id=model.get("code") or "en",
            audio_prompt_path=clone if os.path.isfile(clone) else None,
        )
    return np.asarray(wave.squeeze(0).float().cpu().numpy(), dtype="float32"), int(tts.sr)


def _speak_mms(text: str, model: dict[str, Any], job: str, speed: float):
    """MMS — one small VITS per language, straight out of transformers."""
    import numpy as np  # noqa: PLC0415
    from transformers import AutoTokenizer, VitsModel  # noqa: PLC0415

    t = torch()
    key = f"mms:{model['handle']}"
    if key not in _speech_cache:
        log(job, f"loading MMS {model['handle']}")
        net = VitsModel.from_pretrained(model["path"])
        tok = AutoTokenizer.from_pretrained(model["path"])
        net.to(f"cuda:{_emptiest_device(t)}" if t.cuda.is_available() else "cpu").eval()
        _speech_cache[key] = (net, tok)
    net, tok = _speech_cache[key]
    # VITS states pace as `speaking_rate`, which it inverts into a length
    # scale — so the multiplier means the same thing here as everywhere else.
    net.speaking_rate = speed
    inputs = tok(text, return_tensors="pt").to(net.device)
    with t.no_grad():
        wave = net(**inputs).waveform[0].detach().cpu().numpy()
    return np.asarray(wave, dtype="float32"), int(net.config.sampling_rate)


def _restretch(wave, rate: int, speed: float, job: str):
    """Change duration without changing pitch.

    A phase vocoder, so the voice keeps its character — resampling would make a
    slower line sound lower, which is the wrong kind of slow.
    """
    import numpy as np  # noqa: PLC0415

    try:
        import librosa  # noqa: PLC0415

        out = librosa.effects.time_stretch(
            np.asarray(wave, dtype="float32"), rate=float(speed)
        )
        return np.asarray(out, dtype="float32"), rate
    except Exception as exc:
        # Pace is a preference; losing it must not lose the line.
        log(job, f"kept the natural pace, stretching failed: {exc}")
        return wave, rate


def generate_speech(
    text: str,
    voice: str,
    path: str,
    model: dict[str, Any],
    job: str,
    speed: float = 1.0,
) -> float:
    """Speak the dialogue. Three engines, one contract: return the duration.

    A voice is a couple of GB at most, and speech runs before every clip with
    a line: the warm video pipeline (and the lip-sync stack) stay where they
    are unless the voice genuinely does not fit beside them."""
    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    # Kokoro runs on the CPU and needs no card at all.
    if (model.get("engine") or "kokoro") != "kokoro":
        _make_room(SPEECH_ROOM_BYTES, job)

    engine = model.get("engine") or "kokoro"
    speed = float(speed) if speed and speed > 0 else 1.0
    if FAKE:
        rate = 24000
        n = int(rate * max(1.0, len(text) / 14.0) / speed)
        sf.write(path, [0.15 * math.sin(i / 30.0) for i in range(n)], rate)
        return n / rate

    pace = "" if speed == 1.0 else f" at {speed:g}x"
    log(job, f"speaking with {engine} ({model.get('code')}){pace}")
    # Only Kokoro's own pace control is trustworthy — measured on this machine,
    # it lands within 3% of what it is asked for. XTTS ignores values above 1.0
    # and drags badly below it (0.85x produced a clip 60% longer than asked),
    # and MMS moves about a third of the distance. Those two are spoken at their
    # natural pace and corrected afterwards, where the result is exact.
    native = speed if engine == "kokoro" else 1.0
    if engine == "xtts":
        wave, rate = _speak_xtts(text, model, job, native)
    elif engine == "chatterbox":
        wave, rate = _speak_chatterbox(text, model, job)
    elif engine == "mms":
        wave, rate = _speak_mms(text, model, job, native)
    else:
        wave, rate = _speak_kokoro(text, model, job, 24000, native)
    if native != speed:
        wave, rate = _restretch(wave, rate, speed, job)
    wave = np.asarray(wave, dtype="float32")
    if wave.size == 0:
        raise RuntimeError("the dialogue produced no audio")
    sf.write(path, wave, rate)
    return len(wave) / rate


def wav_seconds(path: str) -> float:
    """Length of a wav, read from its header — no decode, no dependency."""
    import soundfile as sf  # noqa: PLC0415

    info = sf.info(path)
    return float(info.frames) / float(info.samplerate)


# What every finished clip's audio track is written at. 48 kHz because that is
# what LTX-2's vocoder emits and what video carries; the speech engines are
# 16-24 kHz and upsampling them loses nothing.
MIX_RATE = 48000

# Loudness range allowed to survive normalisation, in LU. One number because
# the measuring pass and the applying pass have to ask for the same thing:
# handed different targets they disagree about the gain, and linear mode is
# refused for a mismatch that only shows up as the dynamic sound coming back.
MIX_LRA = 11

# Below this a source is not a quiet take, it is a failed one.
#
# `loudnorm` does what it is told: handed a track sitting at -55 dBFS it applies
# thirty-odd dB of gain to reach the target, and what comes back is not quiet
# sound made audible, it is a noise floor made audible. That is the "terrible
# noise" a silent LTX-2 track turns into. Measured before the filter runs, so a
# source this quiet is dropped rather than amplified.
#
# -50 rather than a rounder number, and the margin is deliberate: the runs rated
# by ear put an intelligible line at -41 dBFS and noise at -55 and below. A
# threshold between them is a threshold fitted to six samples, so it sits nearer
# the noise end — throwing away a quiet take that might have been a good one is
# the worse error, and the level is logged either way.
#
# The SAME number as `ltx2_adapter.SILENCE_DBFS`, and it has to be: when the two
# disagreed, a track between them was kept by one stage and dropped by the
# other, and the clip shipped with no sound and no fallback bed.
QUIET_DBFS = -50.0


def makes_own_sound(spec: dict[str, Any]) -> bool:
    """True when the video model denoises its soundtrack with its picture."""
    return spec.get("pipeline") in ("LTX2ImageToVideoPipeline", "ltx25")


def wav_level_dbfs(path: str) -> float:
    """The level that decides whether a wav carries sound, in dBFS.

    The LOUDEST `LEVEL_WINDOW` of it, not its whole-file RMS. Whole-file RMS
    scores a track for how much of it is silence, which is the wrong question
    asked of exactly the wrong material: a spoken line is mostly pauses, and
    every pause drags the number toward the gate. A real clip measured -51.5
    dBFS end to end and -43.0 dBFS across its loudest tenth of a second — the
    first is below the threshold, the second is 7 dB clear of it, and the
    audible content is the same content either way.

    A failed decode has nothing that survives this either: a vocoder handed
    latents it cannot read emits a flat floor near -100 dBFS, so its loudest
    window is also near -100. The measure separates "quiet" from "empty",
    which is the distinction the gate was always trying to make.

    -inf for digital silence.
    """
    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    data, rate = sf.read(path, dtype="float32", always_2d=True)
    if data.size == 0:
        return -math.inf
    return loudest_dbfs(data.mean(axis=1), rate)


# The window the level is measured over. Long enough that one glottal pulse or
# a click cannot pass a dead track, short enough that a pause cannot fail a
# live one — a syllable is ~200 ms, so this holds one and a bit.
LEVEL_WINDOW = 0.4


def loudest_dbfs(mono: Any, rate: int, window: float = LEVEL_WINDOW) -> float:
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


def _measured(path: str, target: int, peak: int) -> str:
    """`loudnorm` measurement for one source, as extra filter arguments, or "".

    Single-pass `loudnorm` is DYNAMIC — not an opinion, its own report: run the
    chain this used to build with `print_format=json` and it answers
    `"normalization_type": "dynamic"`. Dynamic means the gain RIDES the track
    and a true-peak limiter squashes whatever pokes through. On a generated
    track arriving 15-35 dB under target that is not a trim, it is the loudest
    thing happening to the sound, and on a voice it is heard as roughness — the
    breathy, strained quality that reads as hoarse.

    Measuring first turns the same filter linear: one constant gain for the
    whole track, no limiter, nothing moving. It costs one extra ffmpeg pass
    over a few seconds of audio.

    Every failure path returns "" and the caller falls back to the single-pass
    chain, because a rougher mix beats no mix — this is a quality pass, and it
    is never allowed to be the reason a clip has no sound.
    """
    cmd = [
        ffmpeg_exe(), "-hide_banner", "-nostats", "-i", path,
        "-af", f"loudnorm=I={target}:TP={peak}:LRA={MIX_LRA}:print_format=json",
        "-f", "null", "-",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        # ffmpeg prints the report to stderr; the JSON is the last object there.
        text = f"{getattr(r, 'stderr', '') or ''}{getattr(r, 'stdout', '') or ''}"
        start, end = text.rfind("{"), text.rfind("}")
        if start < 0 or end < start:
            return ""
        m = json.loads(text[start:end + 1])
        got = {k: float(m[f"input_{k.lower()}"]) for k in ("I", "TP", "LRA", "thresh")}
    except Exception:
        return ""
    # A source measuring -inf (or NaN) has nothing to scale; linear mode with
    # those numbers is undefined, so leave it to the dynamic path to reject.
    if not all(math.isfinite(v) for v in got.values()):
        return ""
    return "".join(f":measured_{k}={v}" for k, v in got.items()) + ":linear=true"


def mix_tracks(
    speech: str | None,
    ambience: str | None,
    out: str,
    seconds: float,
    speech_gain: float = 1.0,
    music_gain: float = 1.0,
    log_quiet: Any = None,
) -> str | None:
    """One track out of up to two, at a predictable level. Writes PCM: `out`
    must be a .wav, since the mux is the only place this audio is compressed.

    Every source here arrives at whatever level its model happened to produce,
    and a lone track used to be passed through untouched — which is why output
    volume varied by engine and was usually too loud. Both are normalised to a
    broadcast target first, so the sliders trim a known level rather than an
    arbitrary one. The bed sits well under the dialogue because speech that
    fights the soundtrack is speech nobody can follow.
    """
    # Dropped BEFORE the normaliser, not trusted to it. A source below the
    # floor carries no sound to recover, and normalising it only raises what is
    # underneath — see QUIET_DBFS.
    for name, path in (("speech", speech), ("soundtrack", ambience)):
        if not path or not os.path.exists(path):
            continue
        level = wav_level_dbfs(path)
        if level < QUIET_DBFS:
            if log_quiet:
                log_quiet(
                    f"dropping the {name}: {level:.0f} dBFS is silence, and "
                    "normalising it would only make its noise floor audible"
                )
            if name == "speech":
                speech = None
            else:
                ambience = None
    if not speech and not ambience:
        return None

    # Loudness targets, in LUFS. -16 is about right for something watched on a
    # laptop; the bed at -32 is a clear 16 dB below it.
    # `loudnorm` measures at 192 kHz and emits at 192 kHz, so without the
    # resample the muxer was handed a rate no source had and wrote 96 kHz AAC —
    # legal, four times the bitrate it needs, and the first thing a picky player
    # refuses. Pinned here rather than at the mux so both branches agree.
    # Everything above ~8 kHz in a GENERATED track is synthesized: the audio
    # models work in 16 kHz mel, and a bandwidth-extension stage invents the
    # top octaves on the way to 48 kHz. What it invents includes steady tonal
    # whistles — measured on real clips at 9.6-13.2 kHz, 2.6x over the local
    # baseline — which the ear reads as "squeaky". A -12 dB shelf above 9 kHz
    # takes them down 5-6 dB while changing the voice band by 0.00 dB
    # (measured, not asserted: speech content stops at the mel's 8 kHz).
    # Never applied to the TTS speech track, which is real synthesis to full
    # bandwidth and has no BWE stage to clean up after.
    SOFTEN_BWE = "treble=g=-12:f=9000,"

    def chain(
        index: int, source: str, target: int, peak: int, gain: float,
        soften: bool = False,
    ) -> str:
        return (
            f"[{index}:a]loudnorm=I={target}:TP={peak}:LRA={MIX_LRA}"
            + _measured(source, target, peak)
            + f",aresample={MIX_RATE},"
            + (SOFTEN_BWE if soften else "")
            + f"volume={max(0.0, gain):.3f}"
        )

    inputs: list[str] = []
    filters: list[str] = []
    labels: list[str] = []
    if speech:
        inputs += ["-i", speech]
        filters.append(chain(len(labels), speech, -16, -1, speech_gain) + "[sp]")
        labels.append("[sp]")
    if ambience:
        inputs += ["-i", ambience]
        # Ducked under dialogue only when there IS dialogue.
        target = -32 if speech else -20
        filters.append(
            chain(len(labels), ambience, target, -2, music_gain, soften=True)
            + "[bed]"
        )
        labels.append("[bed]")

    graph = ";".join(filters)
    if len(labels) == 2:
        graph += f";{labels[0]}{labels[1]}amix=inputs=2:duration=longest:dropout_transition=0[a]"
        final = "[a]"
    else:
        final = labels[0]
    # Exactly the clip's length: `-t` below trims a long track, and this pads a
    # short one with silence. The muxer's `-shortest` cuts the PICTURE to the
    # sound, so a soundtrack 0.2 s short (MMAudio rounds to its own frame
    # grid) used to drop the clip's last frames.
    graph += f";{final}apad[padded]"
    final = "[padded]"

    # PCM, and the caller's path is a .wav for it — never a compressed
    # intermediate. Letting the extension pick the codec made this an AAC file,
    # and ffmpeg's default rate for one mono stream is 70 kb/s: the mix was
    # encoded at 70k, decoded, and re-encoded at the mux's 192k. Two lossy
    # generations, the second unable to recover anything the first threw away,
    # and 70 kb/s of a synthesized voice is smeared and rough exactly where
    # hoarseness lives. The `-b:a 192k` at the mux was measuring a corpse.
    cmd = [
        ffmpeg_exe(), "-y", "-loglevel", "error", *inputs,
        "-filter_complex", graph, "-map", final,
        # Float PCM, matching what the sources hand over and what the AAC
        # encoder wants: the whole chain from vocoder to mux now quantises
        # exactly once, at the end, on a signal that has already been raised
        # to its target level and therefore uses the word it is given.
        "-c:a", "pcm_f32le", "-ar", str(MIX_RATE), "-t", f"{seconds:.3f}", out,
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out




def _foley(
    prompt: str, negative: str, seconds: float, video: str, path: str,
    model: dict[str, Any], job: str,
) -> None:
    """MMAudio: a soundtrack for the clip, conditioned on its frames AND the
    prompt. Every file comes from the downloaded directories — MMAudio would
    otherwise fetch its frame reader and vocoder from the hub mid-render."""
    import soundfile as sf  # noqa: PLC0415

    t = torch()
    import mmaudio.ext.autoencoder.autoencoder as ae  # noqa: PLC0415
    import mmaudio.model.utils.features_utils as fu  # noqa: PLC0415
    from mmaudio.eval_utils import all_model_cfg, generate, load_video  # noqa: PLC0415
    from mmaudio.model.flow_matching import FlowMatching  # noqa: PLC0415
    from mmaudio.model.networks import get_my_mmaudio  # noqa: PLC0415

    parts = model.get("parts") or {}
    clip_dir, vocoder_dir = parts.get("mmaudio-clip", ""), parts.get("mmaudio-vocoder", "")
    for name, where in (("frame reader", clip_dir), ("vocoder", vocoder_dir)):
        if not where or not os.path.isdir(where):
            raise RuntimeError(f"MMAudio's {name} is missing ({where or 'not set'}) — download it again")
    # Point the two hub lookups at the local copies, for this call only.
    real_clip, real_vocoder = fu.create_model_from_pretrained, ae.BigVGANv2.from_pretrained
    fu.create_model_from_pretrained = lambda _name, **kw: real_clip(f"local-dir:{clip_dir}", **kw)
    ae.BigVGANv2.from_pretrained = lambda _name, **kw: real_vocoder(vocoder_dir, **kw)
    cfg = all_model_cfg["large_44k_v2"]
    root = model["path"]
    device = f"cuda:{_emptiest_device(t)}" if t.cuda.is_available() else "cpu"
    dtype = t.bfloat16
    net = feats = None
    try:
        log(job, f"MMAudio: loading on {device} — {_vram()}")
        net = get_my_mmaudio(cfg.model_name).to(device, dtype).eval()
        net.load_weights(t.load(os.path.join(root, "weights", "mmaudio_large_44k_v2.pth"),
                                map_location=device, weights_only=True))
        feats = fu.FeaturesUtils(
            tod_vae_ckpt=os.path.join(root, "ext_weights", "v1-44.pth"),
            synchformer_ckpt=os.path.join(root, "ext_weights", "synchformer_state_dict.pth"),
            enable_conditions=True, mode=cfg.mode, bigvgan_vocoder_ckpt=None,
            need_vae_encoder=False,
        ).to(device, dtype).eval()
        seq = cfg.seq_cfg
        clip_frames = sync_frames = None
        if video and os.path.exists(video):
            info = load_video(video, float(seconds))
            clip_frames = info.clip_frames.unsqueeze(0)
            sync_frames = info.sync_frames.unsqueeze(0)
            seconds = info.duration_sec
        else:
            log(job, "MMAudio: no clip to watch — scoring from the prompt alone")
        seq.duration = float(seconds)
        net.update_seq_lengths(seq.latent_seq_len, seq.clip_seq_len, seq.sync_seq_len)
        rng = t.Generator(device=device)
        rng.manual_seed(int(model.get("seed") or 42))
        fm = FlowMatching(min_sigma=0, inference_mode="euler",
                          num_steps=int(model.get("steps") or 25))
        log(job, f"MMAudio: scoring {seconds:.1f} s — prompt: {prompt[:80]!r}")
        with t.inference_mode():
            audio = generate(clip_frames, sync_frames, [prompt], negative_text=[negative],
                             feature_utils=feats, net=net, fm=fm, rng=rng,
                             cfg_strength=float(model.get("guidance") or 4.5))
        wave = audio.float().cpu()[0].numpy()
        sf.write(path, wave.T if wave.ndim == 2 else wave, seq.sampling_rate, subtype="FLOAT")
    finally:
        fu.create_model_from_pretrained, ae.BigVGANv2.from_pretrained = real_clip, real_vocoder
        del net, feats
        _release(None)


def generate_audio(
    prompt: str, seconds: float, path: str, model: dict[str, Any], job: str,
    negative: str = "", video: str = "",
) -> None:
    import soundfile as sf  # noqa: PLC0415

    # Room for the soundtrack model, freeing only as much as it takes: the
    # warm video pipeline normally stays, so the next clip does not reload it.
    _make_room(SOUNDTRACK_ROOM_BYTES, job)

    if FAKE:
        rate = 16000
        n = int(rate * seconds)
        sf.write(path, [0.2 * math.sin(i / 24.0) for i in range(n)], rate)
        return
    if model.get("pipeline") == "MMAudio":
        _foley(prompt, negative, seconds, video, path, model, job)
        return
    raise RuntimeError(f"no soundtrack engine for {model.get('pipeline')!r}")


# --------------------------------------------------------------------------
# operations


def op_probe(req: dict[str, Any]) -> dict[str, Any]:
    info: dict[str, Any] = {
        "gpus": gpu_info(),
        "fake": FAKE,
        "resident": _current.key if _current else "",
        "vram": _vram(),
    }
    if not FAKE:
        try:
            import diffusers  # noqa: PLC0415

            info["torch"] = torch().__version__
            info["diffusers"] = diffusers.__version__
            info["cuda"] = torch().version.cuda
        except Exception as exc:
            info["error"] = str(exc)
    return info


def _stop_comfy() -> bool:
    """End the ComfyUI server if one is up. Never imports it just to ask."""
    mod = sys.modules.get("comfy_backend")
    return bool(mod and mod.stop())


def _comfy_setup(req: dict[str, Any], job: str) -> tuple[Any, dict[str, str], int]:
    """The ComfyUI server config for this request, its role files, its card.

    The card is chosen, and room made, the same way as for diffusers: every
    pipeline this worker holds goes first, because the ComfyUI child cannot
    see them and would plan against memory that is already taken."""
    import comfy_backend  # noqa: PLC0415

    comfy = req.get("comfy") or {}
    files = dict(comfy.get("files") or {})
    if not comfy.get("dir") or not os.path.isdir(comfy["dir"]):
        raise RuntimeError(f"ComfyUI is missing ({comfy.get('dir') or 'not set'})")
    for role, path in files.items():
        if not os.path.exists(path):
            raise RuntimeError(f"ComfyUI {role} is missing ({path}) — download the model again")
    t = torch()
    if _current is not None or _parked:
        unload()
    # A warm server keeps its card and reserve: re-measured, its own VRAM made
    # the other card look emptier, the config changed, and it restarted.
    warm = comfy_backend._server
    if warm is not None and warm.proc.poll() is None:
        device, reserve = warm.config.device, int(warm.config.reserve_gb * 1e9)
    else:
        device = _emptiest_device(t)
        total = int(t.cuda.mem_get_info(device)[1])
        # ComfyUI keeps this much free on its card, on top of what other apps
        # are measured to hold (dynamic VRAM). The display card keeps the same
        # reserve diffusers models leave it; a headless card keeps 1 GB of slack.
        reserve = (
            _display_reserve(total, _baseline_used(t, device))
            if device in _display_devices() else 1 << 30
        )
    loras = [_lora_path(l) for l in (req.get("loras") or [])]
    config = comfy_backend.Config(
        comfy_dir=comfy["dir"],
        device=device,
        reserve_gb=round(reserve / 1e9, 1),
        work_dir=comfy.get("work") or os.path.join(HOME, "comfy-work"),
        model_dirs=comfy_backend.model_dirs_for(files, loras),
    )
    return config, files, device


def _lora_path(l: dict[str, Any]) -> str:
    path = l["path"]
    if not os.path.isabs(path):
        path = os.path.join(LORAS, path)
    if not os.path.exists(path):
        raise RuntimeError(f"adapter missing: {path}")
    return path


def _comfy_loras(req: dict[str, Any], job: str) -> list[tuple[str, float]]:
    """The user's adapters as (file name, strength) — ComfyUI finds them by
    name in the folders `_comfy_setup` registered."""
    out = []
    for l in req.get("loras") or []:
        path = _lora_path(l)
        strength = float(l.get("strength", 1.0))
        log(job, f"applying {os.path.basename(path)} at {strength:g}")
        out.append((os.path.basename(path), strength))
    return out


def _comfy_progress(job: str, loaders: int):
    """(status, step) callbacks that turn ComfyUI's events into ours."""
    stage = {"n": 0}

    def status(msg: str) -> None:
        log(job, msg)
        if msg != "sampling":
            stage["n"] += 1
            emit({"id": job, "ev": "progress", "phase": "load",
                  "step": min(stage["n"], loaders), "steps": loaders, "message": msg})

    def step(value: int, total_steps: int) -> None:
        emit({"id": job, "ev": "progress", "phase": "run", "step": value,
              "steps": total_steps, "mode": "vram", "modeDetail": "ComfyUI"})
        # ComfyUI samples in its own process: a pause freezes that process
        # (this loop waits with it, so nothing times out) and thaws it after.
        if os.path.exists(PAUSE_FLAG):
            import comfy_backend  # noqa: PLC0415

            comfy_backend.freeze(True)
            try:
                _await_resume(job)
            finally:
                comfy_backend.freeze(False)

    return status, step


def _comfy_image(req: dict[str, Any], spec: dict[str, Any], job: str, steps: int, seed: int):
    """One still from a model only ComfyUI can run (Krea 2 / Kroma)."""
    import comfy_backend  # noqa: PLC0415

    config, files, device = _comfy_setup(req, job)
    t = torch()
    dtype = comfy_backend.weight_dtype(
        str(req.get("quantMode") or "").strip().lower(),
        os.path.getsize(files["unet"]),
        _usable_free(t, device),
    )
    given = req.get("guidance")
    cfg = float(spec["guidance"] if given is None else given)
    log(job, f"ComfyUI · {spec['pipeline']} · cuda:{device} · weights {dtype} · "
             f"{req['width']}x{req['height']} · {steps} steps · CFG {cfg:g}")
    graph = comfy_backend.krea2_workflow(
        unet=os.path.basename(files["unet"]),
        clip=os.path.basename(files["clip"]),
        vae=os.path.basename(files["vae"]),
        dtype=dtype,
        prompt=req["prompt"],
        negative=req.get("negative") or "",
        width=int(req["width"]),
        height=int(req["height"]),
        steps=steps,
        cfg=cfg,
        seed=seed,
        loras=_comfy_loras(req, job),
    )
    status, step = _comfy_progress(job, 4)
    return comfy_backend.render(config, graph, lambda m: log(job, m), step, status)


def _comfy_video_graph(
    req: dict[str, Any], spec: dict[str, Any], files: dict[str, str], image: str,
    width: int, height: int, frames: int, fps: float, steps: int, seed: int,
    loras: list[tuple[str, float]], job: str,
) -> dict[str, Any]:
    """The workflow for one pass of a ComfyUI video model."""
    import comfy_backend as cb  # noqa: PLC0415

    name = {role: os.path.basename(path) for role, path in files.items()}
    given = req.get("guidance")
    cfg = float(spec["guidance"] if given is None else given)
    prompt, negative = req["prompt"], req.get("negative") or ""
    kind = spec["pipeline"]
    if kind == "wan22-i2v":
        distill = steps <= cb.WAN_DISTILL_MAX_STEPS and "lora_high" in name
        if not distill and cfg <= 1.0:
            # The full recipe without guidance is the distilled model's
            # setting on weights that were not distilled — mush.
            cfg = 3.5
        log(job, f"Wan 2.2 · {'lightx2v 4-step distill, CFG 1' if distill else f'full recipe, CFG {cfg:g}'}"
                 f" · {steps} steps · experts switch at step {max(1, steps // 2)}")
        return cb.wan22_i2v_workflow(
            high=name["high"], low=name["low"], clip=name["clip"], vae=name["vae"],
            image=image, prompt=prompt, negative=negative, width=width, height=height,
            frames=frames, steps=steps, cfg=1.0 if distill else cfg, seed=seed,
            distill=(name["lora_high"], name["lora_low"]) if distill else None, loras=loras,
        )
    if kind == "hunyuan15-i2v":
        return cb.hunyuan15_i2v_workflow(
            unet=name["unet"], clip=name["clip"], clip2=name["clip2"], vae=name["vae"],
            clip_vision=name["clip_vision"], image=image, prompt=prompt, negative=negative,
            width=width, height=height, frames=frames, steps=steps, cfg=cfg, seed=seed,
            loras=loras,
        )
    if kind == "ltx25":
        log(job, "LTX-2.5 · distilled, two stages: 8 steps at half size, x2 latent "
                 "upscale, 3 refine steps — picture and sound together")
        return cb.ltx25_i2v_workflow(
            unet=name["unet"], clip=name["clip"], vae=name["vae"], audio_vae=name["audio_vae"],
            upscaler=name["upscaler"], image=image, prompt=prompt, negative=negative,
            width=width, height=height, frames=frames, fps=int(round(fps)), seed=seed,
            loras=loras,
        )
    raise RuntimeError(f"no ComfyUI video workflow called {kind!r}")


def _render_comfy_video(
    req: dict[str, Any], spec: dict[str, Any], job: str, first: Any,
    width: int, height: int, per_segment: int, segments: int,
    steps: int, fps: float, seed: int, tmp_audio: str,
) -> tuple[list, str | None]:
    """Frames — and, for LTX-2.5, its own soundtrack — from ComfyUI.

    A model that makes its own sound renders whole (the plan gives it one
    segment); the others are stitched like `_render_segmented`: each pass
    starts from the previous pass's last frame, which is then dropped."""
    import comfy_backend  # noqa: PLC0415

    config, files, device = _comfy_setup(req, job)
    loras = _comfy_loras(req, job)
    log(job, f"ComfyUI · {spec['name']} · cuda:{device} · {width}x{height} · "
             f"{segments} x {per_segment} frames @ {fps:g} fps")
    frames: list = []
    sound = None
    conditioning = first
    for seg in range(segments):
        image = comfy_backend.stage_image(config, conditioning, f"{job}-{seg}")
        graph = _comfy_video_graph(
            req, spec, files, image, width, height, per_segment, fps, steps,
            (seed + seg) % (2**53), loras, job,
        )
        status, step = _comfy_progress(job, 6)

        def seg_step(value: int, total: int, _seg=seg) -> None:
            # Segments share one bar, as `_render_segmented` does.
            step(_seg * total + value, total * segments)

        want_sound = makes_own_sound(spec) and bool(req.get("audio"))
        out, got = comfy_backend.render_frames(
            config, graph, lambda m: log(job, m), seg_step, status,
            audio_to=os.path.join(tmp_audio, "native.flac") if want_sound else "",
        )
        if not out:
            raise RuntimeError("ComfyUI finished without any frames")
        frames.extend(out if seg == 0 else out[1:])
        conditioning = out[-1]
        sound = sound or got
    if not sound:
        return frames, None
    # The mixer and muxer read WAV.
    wav = os.path.join(tmp_audio, "native.wav")
    subprocess.run(
        [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", sound, "-c:a", "pcm_s16le", wav],
        check=True,
    )
    return frames, wav


def op_image(req: dict[str, Any]) -> dict[str, Any]:
    job, spec = req["id"], req["model"]
    width, height = req["width"], req["height"]
    target_w, target_h = req.get("targetWidth", width), req.get("targetHeight", height)
    steps = int(req.get("steps") or spec["steps"])
    seed = int(req["seed"])

    emit({"id": job, "ev": "progress", "phase": "load", "step": 0, "steps": steps})
    notice = {"text": ""}
    if spec.get("backend") == "comfy" and not FAKE:
        image = _comfy_image(req, spec, job, steps, seed)
    elif FAKE:
        load_pipeline(spec, req["path"], job)  # residency, so the swap is testable
        image = fake_image(width, height, seed)
        for i in range(steps):
            if FAKE_STEP_MS:
                time.sleep(FAKE_STEP_MS / 1000.0)
            emit({"id": job, "ev": "progress", "phase": "run", "step": i + 1, "steps": steps})
    else:
        t = torch()
        kwargs: dict[str, Any] = {
            "prompt": req["prompt"],
            "height": height,
            "width": width,
            "num_inference_steps": steps,
            "callback_on_step_end": progress_cb(job, "run", steps),
        }
        cfg = _CFG_ARG.get(spec["pipeline"], "guidance_scale")
        # `or` would have read a guidance of 0 as "unset" and quietly replaced
        # it — and 0 is exactly what a distilled model wants.
        given = req.get("guidance")
        scale = float(spec["guidance"] if given is None else given)
        # One convention in, each pipeline's own convention out — see _CFG_OFFSET.
        kwargs[cfg] = max(0.0, scale - _CFG_OFFSET.get(spec["pipeline"], 0.0))
        if req.get("image"):
            # An editing model: the picture to change rides with the prompt.
            from PIL import Image  # noqa: PLC0415

            kwargs["image"] = flat_rgb(Image.open(req["image"]))
        if req.get("negative"):
            kwargs["negative_prompt"] = req["negative"]
        elif cfg == "true_cfg_scale" and kwargs[cfg] > 1:
            # This pipeline gates real guidance on BOTH a scale above 1 and a
            # negative prompt: `do_true_cfg = true_cfg_scale > 1 and
            # has_neg_prompt`. With the negative switch off — the default — the
            # scale the user set was silently doing nothing at all, and the
            # model rendered unguided. diffusers says so in a warning this
            # worker silences, so it looked like the model ignoring the prompt.
            kwargs["negative_prompt"] = " "

        sampler = str(req.get("sampler") or "default")
        # The UI speaks the A1111 convention people know: 1 is no skip at all,
        # 2 is the anime-model default. diffusers counts the layers skipped,
        # so it is one less, and absent rather than 0 when nothing is skipped.
        clip_skip = int(req.get("clipSkip") or 0)

        def render(pipe):
            _apply_sampler(pipe, sampler, job)
            notice["text"] = _prompt_notice(pipe, req["prompt"])
            if notice["text"]:
                log(job, notice["text"])
            call = dict(kwargs)
            if clip_skip > 1 and _accepts(pipe, "clip_skip"):
                call["clip_skip"] = clip_skip - 1
            # A fresh generator per attempt keeps a retry deterministic.
            return pipe(
                generator=t.Generator(device="cpu").manual_seed(seed), **call
            ).images[0]

        # A model already known to blank under dynamic float8 starts at the
        # arrangement that works, rather than paying a sampling run to be
        # told again.
        # What the user picked on the model row wins: they may have rendered
        # both and decided. Only when they have left it on Auto does the
        # engine fall back to what it learned by itself.
        chosen = str(req.get("quantMode") or "").strip().lower()
        known_unstable = not chosen and _fp8_unstable(str(spec.get("id", "")))
        # Say what will ACTUALLY be built, not what was asked for: the env
        # override outranks both the row and the remembered verdict, and a log
        # line announcing the one that lost is how a measurement gets
        # attributed to the wrong arrangement.
        effective = _quant_mode(chosen or ("fp8w" if known_unstable else ""))
        why = (
            "chosen on the model row" if chosen
            else "this model is known to NaN with quantised activations"
            if known_unstable else "the default"
        )
        if os.environ.get("AIPRO_MEDIA_QUANT", "").strip().lower() in ("nf4", "fp8w", "fp8"):
            why = "forced by AIPRO_MEDIA_QUANT"
        log(job, f"quantisation: {effective} ({why})")
        try:
            image = run_with_oom_retry(
                spec, req["path"], job, render, req.get("loras") or [],
                quant_mode=chosen or ("fp8w" if known_unstable else ""),
            )
        except NaNLatents as exc:
            # Caught in the first second rather than at the end of the run.
            log(job, f"{exc} — float8 activations overflow on this model; "
                     "rebuilding with float8 weights only")
            _note_fp8_unstable(str(spec.get("id", "")), job)
            exc.__traceback__ = None
            unload()
            image = run_with_oom_retry(
                spec, req["path"], job, render, req.get("loras") or [],
                quant_mode="fp8w",
            )
        # A uniform frame is never a refusal — this engine has no filter to
        # refuse with. It is NaN, and float8 is by far its likeliest source, so
        # the one thing worth spending a second render on is bf16.
        if _is_blank(image):
            # A uniform frame is a NaN, and the activations are its likeliest
            # source — so the first thing to try is float8 WITHOUT activation
            # quantisation, not sixteen bits. It costs some speed and no
            # memory, where bfloat16 doubles a 20 GB denoiser and pushes it
            # off the card into streaming: measured on Qwen-Image, one blank
            # frame turned a resident run into a hybrid one that then had to
            # sample the whole thing a second time.
            log(job, "blank frame — retrying with float8 weights only, "
                     "activations in bfloat16")
            _note_fp8_unstable(str(spec.get("id", "")), job)
            unload()
            image = run_with_oom_retry(
                spec, req["path"], job, render, req.get("loras") or [],
                quant_mode="fp8w",
            )
            if _is_blank(image):
                log(job, "still blank — retrying in bfloat16, no quantisation")
                unload()
                image = run_with_oom_retry(
                    spec, req["path"], job, render, req.get("loras") or [],
                    no_quant=True,
                )
            if _is_blank(image):
                raise RuntimeError(BLANK_MESSAGE)

    image = settle_alpha(lanczos(image, target_w, target_h))
    image.save(req["out"], format="PNG")
    return {
        "path": req["out"],
        "width": target_w,
        "height": target_h,
        "seed": seed,
        "notice": "" if FAKE else notice["text"],
    }


def _run_lipsync(
    req: dict[str, Any],
    spec: dict[str, Any],
    job: str,
    steps: int,
    fps: float,
    seed: int,
) -> list:
    """Frames whose mouth follows the speech track.

    Everything the model needs is already on disk — the base and the audio
    encoder arrive as companions of this model, so a missing one is a bug in
    the downloader, not something to paper over here.
    """
    speech = req.get("speechPath") or ""
    if not speech or not os.path.exists(speech):
        raise RuntimeError(
            "the lip-sync model needs a spoken line — put the dialogue in quotes"
        )
    base = req.get("basePath") or ""
    wav2vec = req.get("audioEncoderPath") or ""
    for label, path in (("base model", base), ("audio encoder", wav2vec)):
        if not path or not os.path.isdir(path):
            raise RuntimeError(f"the lip-sync {label} is not downloaded ({path})")

    import echomimic  # noqa: PLC0415

    t = torch()
    # Clear the diffusers pipeline off the card, but keep our own weights: this
    # is the one caller that wants them.
    unload(include_lipsync=False)
    gpus = gpu_info()
    card = min((g["memGB"] for g in gpus), default=0) * 1_000_000_000
    # Measured from the files, like every other placement decision here. The
    # base and the lip-sync weights together are ~27 GB, so asking the card's
    # capacity instead of the model's size put all of it resident and OOMed on
    # the way in. Half the card is the ceiling: the rest is activations.
    need = _weights_bytes(base) + _weights_bytes(req["path"])
    offload = card <= 0 or need > card * 0.5
    log(job, f"lip-sync weights {need / 1e9:.1f} GB, card {card / 1e9:.0f} GB"
        + (" — offloading" if offload else " — resident"))

    loaded = echomimic.load(
        base, req["path"], wav2vec, t.bfloat16, lambda m: log(job, m)
    )

    def on_step(step: int, total: int) -> None:
        _await_resume(job)
        emit({
            "id": job, "ev": "progress", "phase": "run",
            "step": step, "steps": total,
        })

    return echomimic.generate(
        loaded,
        req["image"],
        speech,
        req["prompt"],
        req.get("negative") or "",
        width=int(req["width"]),
        height=int(req["height"]),
        fps=int(spec.get("fps") or fps),
        max_frames=int(spec.get("maxFrames") or 121),
        steps=steps,
        guidance=float((spec.get("guidance") or 6.0) if req.get("guidance") is None else req["guidance"]),
        audio_guidance=float(spec.get("audioGuidance") or 3.0),
        audio_scale=float(spec.get("audioScale") or 1.0),
        seed=seed,
        offload=offload,
        log=lambda m: log(job, m),
        on_step=on_step,
        device=f"cuda:{_emptiest_device(t)}" if t.cuda.is_available() else "cpu",
    )


def _finish_video(
    req: dict[str, Any],
    frames: list,
    fps: float,
    target_w: int,
    target_h: int,
    seed: int,
    job: str,
    native_wav: str | None = None,
) -> dict[str, Any]:
    """Resize, lay the audio over the frames, write the file.

    Shared by both video routes — the deaf models and the lip-sync one — so a
    clip is muxed and reported exactly one way whichever made it.
    """
    # Same rule as the still: a clip of uniform frames is a numerical failure,
    # and saying so beats muxing eight minutes of black into an MP4.
    if not FAKE and frames and _is_blank(frames[0]) and _is_blank(frames[-1]):
        raise RuntimeError(BLANK_MESSAGE)
    frames = [lanczos(f.convert("RGB"), target_w, target_h) for f in frames]
    clip_seconds = len(frames) / fps

    # The speech track was made BEFORE these frames — see op_speech. The caller
    # sized the clip from its real duration, so nothing has to be padded here.
    speech_wav = req.get("speechPath") or None
    if speech_wav and not os.path.exists(speech_wav):
        speech_wav = None
    ambience_wav = None
    track = None
    audio_failed = ""
    tmpdir = tempfile.mkdtemp(prefix="aipro-")
    try:
        if speech_wav:
            # A rounding edge could still leave the line a frame or two longer
            # than the grid allows; hold the last frame rather than cut a word.
            spoken = wav_seconds(speech_wav)
            needed = int(math.ceil(spoken * fps)) - len(frames)
            if needed > 0:
                log(job, f"holding {needed} frame(s) so the line finishes")
                frames.extend([frames[-1]] * needed)
                clip_seconds = len(frames) / fps
        if native_wav and req.get("audio") and os.path.exists(native_wav):
            # LTX-2 generated its own soundtrack from the same latents as the
            # picture, in the same pass: it is the clip's sound. Any other
            # sound is the app's to ask for (an "audio" request) and to mix.
            log(job, "using the model's own soundtrack — generated with the frames")
            ambience_wav = native_wav
        elif req.get("audio"):
            audio_failed = "the model's own soundtrack came out silent"
        # The spoken line drove the mouth; laying it over the clip is the
        # app's work (it holds the line, and mixes it with what it chooses).
        track = mix_tracks(
            None,
            ambience_wav,
            os.path.join(tmpdir, "mix.wav"),
            clip_seconds,
            log_quiet=lambda m: log(job, m),
        )
        write_video(frames, fps, req["out"], track)
    finally:
        for name in os.listdir(tmpdir):
            os.unlink(os.path.join(tmpdir, name))
        os.rmdir(tmpdir)

    return {
        "path": req["out"],
        "width": target_w,
        "height": target_h,
        "frames": len(frames),
        "fps": fps,
        "seconds": round(len(frames) / fps, 2),
        "seed": seed,
        "hasAudio": bool(track),
        "hasSpeech": False,
        "audioError": audio_failed,
    }



def _render_lipsync(
    req: dict[str, Any], spec: dict[str, Any], job: str,
    steps: int, fps: float, seed: int, total_steps: int,
) -> tuple[list, float, None]:
    """Frames whose mouth follows the speech track.

    Not a diffusers pipeline, not segmented, and its length comes from the
    spoken line rather than from a requested duration — which is why it cannot
    share the loop below.
    """
    frames = _run_lipsync(req, spec, job, steps, fps, seed)
    return frames, float(spec.get("fps") or fps), None


def _render_ltx2(
    req: dict[str, Any], spec: dict[str, Any], job: str, first: Any,
    width: int, height: int, total_frames: int, fps: float,
    steps: int, seed: int, total_steps: int, tmp_audio: str,
) -> tuple[list, str | None]:
    """Frames AND the soundtrack that belongs to them, from one pass.

    Rendered whole rather than in segments: the audio comes out of the same
    denoising run as the picture, so cutting the clip into passes would cut
    the sound at every seam.
    """
    import ltx2_adapter as _ltx2  # noqa: PLC0415

    # A low step count is a request for the distilled fast path: the distill
    # LoRA joins the load (so residency keys on it), the published sigma
    # schedule replaces linspace, and CFG turns off — one forward pass per
    # step instead of two, at a fifth of the steps. Decided HERE because the
    # step count drives the progress total and the adapter set drives the
    # pipeline identity, and both are settled before anything loads.
    loras = list(req.get("loras") or [])
    distill = _ltx2.distill_plan(steps, loras)
    sigmas = None
    if distill:
        log(job, distill["note"])
        loras.append(distill["lora"])
        steps = total_steps = distill["steps"]
        sigmas = distill["sigmas"]

    def render(pipe):
        # Decide tiling HERE, from the clip actually being made.
        #
        # It used to be decided at load time, when nothing knew how many
        # frames at what size were coming — so it was either always on (which
        # cross-fades detail away) or always off (which runs out of memory
        # during the decode, after every sampling step has already been paid
        # for). Both were wrong for the same reason: tiling is a property of
        # the clip, not of the model.
        #
        # The decode's peak is the last stage of the decoder, which holds the
        # clip at FULL resolution with the widest channel count. Measured
        # against that rather than against the weights, because the weights
        # are streaming and are not what runs out.
        need = _ltx2_decode_bytes(width, height, total_frames)
        free = _usable_free(torch(), _exec_device(pipe))
        forced = bool(getattr(pipe, "_aipro_force_tile", False))
        tiled = need > free or forced
        _enable_memory_savers(pipe, tiled)
        if tiled:
            _fit_temporal_tiles(pipe, width, height, total_frames, free, job)
        log(
            job,
            f"decode needs about {need / 1e9:.0f} GB and {free / 1e9:.0f} GB "
            + ("is free — tiling the decode, which costs some detail"
               if need > free else "is free — decoding whole, no tiling"),
        )
        return _ltx2.render_ltx2(
            pipe, first, req["prompt"], req.get("negative") or "",
            width, height, total_frames, fps, steps,
            float(spec["guidance"] if req.get("guidance") is None else req["guidance"]), seed,
            progress_cb(job, "run", total_steps),
            lambda m: log(job, m),
            want_audio=bool(req.get("audio")),
            audio_guidance=float(req.get("audioGuidance") or 0),
            audio_modality=float(req.get("audioModality") or 0),
            sigmas=sigmas,
            distilled=bool(distill),
        )

    # Through the OOM ladder like every other render. It went direct before,
    # which meant a card that came up short ended the run instead of dropping
    # to offload — and left its weights resident on the way out.
    #
    # The clip travels WITH the spec because placement happens inside the
    # load, long before this frame's width and height would otherwise be
    # reachable — and placement cannot size the pass it has to leave room for
    # without them. See `_activation_reserve`.
    placed = {**spec, "_clip": {
        "width": width, "height": height, "frames": total_frames,
        # CFG doubles the activation batch; the distilled path runs without it.
        "batch": 1 if distill else 2,
    }}
    # Said BEFORE the load, not discovered after it: when one step's working
    # set cannot fit the roomiest card even with every weight off it, no
    # placement can save the run. The estimate is deliberately high, so the
    # render is still attempted — but the user hears the likely verdict now,
    # not after minutes of loading and a failed step.
    t = torch()
    if t.cuda.is_available():
        need = _activation_reserve(placed)
        best = max(
            (_usable_free(t, i) for i in range(t.cuda.device_count())),
            default=0,
        )
        if need > best:
            log(job, f"this clip's forward pass wants ~{need / 1e9:.0f} GB "
                     f"and the roomiest card offers {best / 1e9:.0f} GB — "
                     "attempting anyway, but fewer frames or a smaller size "
                     "is probably the fix")
    # The clip honours the same per-model choice the still does. LTX-2's own
    # loader has its own float8 path and ignores a four-bit request; it is
    # said out loud rather than silently applied and dropped.
    clip_quant = str(req.get("quantMode") or "").strip().lower()
    if clip_quant == "nf4" and spec.get("baseFamily") == "ltx2":
        log(job, "LTX-2 builds its own float8 weights — the four-bit choice "
                 "does not apply to it and is ignored for this run")
        clip_quant = ""
    frames, audio, rate = run_with_oom_retry(
        placed, req["path"], job, render, loras, quant_mode=clip_quant
    )
    # LTX-2 denoises picture and sound together, so a silent task cannot skip
    # generating the track — but it must not end up in the file. Asking for
    # video and getting sound anyway is the model overruling the user.
    if not req.get("audio"):
        return frames, None
    return frames, _ltx2.write_audio(
        audio, rate, os.path.join(tmp_audio, "native.wav"),
        lambda m: log(job, m),
    )


def _render_segmented(
    req: dict[str, Any], spec: dict[str, Any], job: str, first: Any,
    width: int, height: int, per_segment: int, segments: int,
    steps: int, fps: float, seed: int, total_steps: int,
) -> list:
    """A clip longer than one pass, stitched.

    Each segment is conditioned on the last frame of the one before, and that
    frame is dropped from the continuation so the seam does not repeat it.
    """
    frames: list = []
    if FAKE:
        load_pipeline(spec, req["path"], job)  # residency, so the swap is testable
    conditioning = first
    for seg in range(segments):
        offset = seg * steps
        if FAKE:
            out = [
                fake_image(width, height, seed + seg * 1000 + i) for i in range(per_segment)
            ]
            for i in range(steps):
                if FAKE_STEP_MS:
                    time.sleep(FAKE_STEP_MS / 1000.0)
                emit({
                    "id": job, "ev": "progress", "phase": "run",
                    "step": offset + i + 1, "steps": total_steps,
                })
        else:
            t = torch()
            kwargs: dict[str, Any] = {
                "prompt": req["prompt"],
                "height": height,
                "width": width,
                "num_frames": per_segment,
                "num_inference_steps": steps,
                "callback_on_step_end": progress_cb(job, "run", steps, offset, total_steps),
            }
            cfg = _CFG_ARG.get(spec["pipeline"], "guidance_scale")
            kwargs[cfg] = float(spec["guidance"] if req.get("guidance") is None else req["guidance"])
            if req.get("negative"):
                kwargs["negative_prompt"] = req["negative"]
            if spec["pipeline"] == "LTXConditionPipeline":
                from diffusers.pipelines.ltx.pipeline_ltx_condition import (  # noqa: PLC0415
                    LTXVideoCondition,
                )

                kwargs["conditions"] = [LTXVideoCondition(image=conditioning, frame_index=0)]
                kwargs["frame_rate"] = fps
            else:
                kwargs["image"] = conditioning

            def render(pipe, _kw=kwargs, _seg=seg):
                return pipe(
                    generator=t.Generator(device="cpu").manual_seed(seed + _seg),
                    **_kw,
                ).frames[0]

            out = run_with_oom_retry(
                spec, req["path"], job, render, req.get("loras") or [],
                quant_mode=str(req.get("quantMode") or "").strip().lower(),
            )

        # The first frame of a continuation repeats the previous last frame.
        frames.extend(out if seg == 0 else out[1:])
        conditioning = out[-1]
    return frames


def _reset_run_state(job: str) -> None:
    """Drop the marks a previous run left on the resident pipeline.

    Only the ones that change what the NEXT run produces. The offload rung
    (`_aipro_offload`) deliberately survives: it is a fact about what fits on
    this machine, it was paid for with a failed run, and it costs speed rather
    than quality. Tiling is the opposite — it costs detail — so it is re-decided
    per clip from that clip's own size.
    """
    pipe = _current.pipe if _current is not None else None
    if pipe is not None and getattr(pipe, "_aipro_force_tile", False):
        log(job, "clearing the tiled-decode flag a previous run set")
        try:
            del pipe._aipro_force_tile
        except Exception:
            pipe._aipro_force_tile = False


def op_video(req: dict[str, Any]) -> dict[str, Any]:
    job, spec = req["id"], req["model"]
    width, height = req["width"], req["height"]
    target_w, target_h = req.get("targetWidth", width), req.get("targetHeight", height)
    steps = int(req.get("steps") or spec["steps"])
    segments = int(req["segments"])
    per_segment = int(req["framesPerSegment"])
    fps = float(req["fps"])
    seed = int(req["seed"])
    total_steps = steps * segments

    # Every run starts from the model as it was loaded, not as the last run
    # left it.
    #
    # `_aipro_force_tile` is set when an out-of-memory retry falls back to a tiled
    # decode, and the pipeline it is set on is the RESIDENT one — so a single
    # tight run used to tile every render after it, in the same process, for
    # the rest of the session. Tiling costs detail, which made the degradation
    # invisible except as "it was better earlier". Cleared here because tiling
    # is a property of the clip being made, exactly as `_render_ltx2` says.
    _reset_run_state(job)

    from PIL import Image  # noqa: PLC0415

    first = flat_rgb(Image.open(req["image"])).resize((width, height), Image.LANCZOS)
    emit({"id": job, "ev": "progress", "phase": "load", "step": 0, "steps": total_steps})

    # Three ways to make a clip, and they share almost nothing: one is not a
    # diffusers pipeline at all, one renders whole because its soundtrack
    # cannot be cut at a seam, and one stitches passes. Each is its own
    # function so this reads as the choice it is, and only the choosing lives
    # here. Every route returns the same three things, so the tail — resize,
    # mux, thumbnail, report — is written once.
    tmp_audio: str | None = None
    try:
        if spec.get("audioDriven") and not FAKE:
            frames, fps, native_wav = _render_lipsync(
                req, spec, job, steps, fps, seed, total_steps
            )
        elif spec.get("backend") == "comfy" and not FAKE:
            tmp_audio = tempfile.mkdtemp(prefix="aipro-comfy-")
            frames, native_wav = _render_comfy_video(
                req, spec, job, first, width, height, per_segment, segments,
                steps, fps, seed, tmp_audio,
            )
        elif spec.get("pipeline") == "LTX2ImageToVideoPipeline" and not FAKE:
            tmp_audio = tempfile.mkdtemp(prefix="aipro-ltx2-")
            frames, native_wav = _render_ltx2(
                req, spec, job, first, width, height,
                segments * per_segment, fps, steps, seed, total_steps, tmp_audio,
            )
        else:
            frames = _render_segmented(
                req, spec, job, first, width, height, per_segment,
                segments, steps, fps, seed, total_steps,
            )
            native_wav = None

        emit({
            "id": job, "ev": "progress", "phase": "encode",
            "step": total_steps, "steps": total_steps,
        })
        return _finish_video(
            req, frames, fps, target_w, target_h, seed, job, native_wav
        )
    finally:
        # The generated track has to outlive the render and die after the mux,
        # which is why it is cleaned up here and not by whoever wrote it.
        if tmp_audio:
            for name in os.listdir(tmp_audio):
                os.unlink(os.path.join(tmp_audio, name))
            os.rmdir(tmp_audio)



def op_speech(req: dict[str, Any]) -> dict[str, Any]:
    """Speak the line, and say how long it took.

    This runs BEFORE any frame is rendered, which is the whole point: the clip
    is then sized to the line instead of the line being crammed into a clip
    someone guessed the length of. It is also what an audio-driven video model
    needs — it cannot lip-sync to audio that does not exist yet.
    """
    job = req["id"]
    text = (req.get("text") or "").strip()
    if not text:
        return {"path": "", "seconds": 0.0}
    emit({"id": job, "ev": "progress", "phase": "speech", "step": 0, "steps": 1})
    seconds = generate_speech(
        text,
        req.get("voice") or "af_heart",
        req["out"],
        req["speechModel"],
        job,
        float(req.get("rate") or 1.0),
    )
    emit({"id": job, "ev": "progress", "phase": "speech", "step": 1, "steps": 1})
    return {"path": req["out"], "seconds": round(float(seconds), 3)}


def op_convert(req: dict[str, Any]) -> dict[str, Any]:
    """A recording said again in another voice: the words, pace and
    intonation stay, the voice becomes the sample's (Chatterbox's own
    converter, on the speech model already loaded)."""
    import soundfile as sf  # noqa: PLC0415
    from chatterbox.vc import ChatterboxVC  # noqa: PLC0415

    job = req["id"]
    for key in ("audio", "voice"):
        if not os.path.isfile(req.get(key) or ""):
            raise RuntimeError(f"input.{key} is not a file: {req.get(key)!r}")
    _make_room(SPEECH_ROOM_BYTES, job)
    emit({"id": job, "ev": "progress", "phase": "speech", "step": 0, "steps": 1})
    tts = _chatterbox(req["speechModel"], job)
    log(job, "changing the voice with Chatterbox")
    wave = ChatterboxVC(tts.s3gen, tts.device).generate(req["audio"], target_voice_path=req["voice"])
    data = wave.squeeze(0).float().cpu().numpy()
    if data.size == 0:
        raise RuntimeError("the recording produced no audio")
    sf.write(req["out"], data, S3GEN_RATE)
    emit({"id": job, "ev": "progress", "phase": "speech", "step": 1, "steps": 1})
    return {"path": req["out"], "seconds": round(len(data) / S3GEN_RATE, 3)}


# Chatterbox's decoder rate (chatterbox.models.s3gen.S3GEN_SR).
S3GEN_RATE = 24000


def _probe_video(path: str) -> tuple[int, int, float, int, float]:
    """(width, height, fps, frames, seconds) of a clip's first video stream."""
    import av  # noqa: PLC0415 — ComfyUI's own dependency

    with av.open(path) as box:
        if not box.streams.video:
            raise RuntimeError(f"no video stream in {os.path.basename(path)}")
        v = box.streams.video[0]
        fps = float(v.average_rate or v.guessed_rate or 0) or 30.0
        secs = float(v.duration * v.time_base) if v.duration else (box.duration or 0) / 1e6
        frames = int(v.frames or round(secs * fps))
        return v.codec_context.width, v.codec_context.height, fps, frames, secs


def op_upscale(req: dict[str, Any]) -> dict[str, Any]:
    """A picture or a clip, bigger and sharper (SeedVR2 in ComfyUI). The
    scale asked is lowered, if need be, so the result stays within the
    model's pixel budget (4K)."""
    import comfy_backend  # noqa: PLC0415

    job, source, video = req["id"], req["source"], bool(req["video"])
    if not os.path.isfile(source):
        raise RuntimeError(f"input is not a file: {source!r}")
    if video:
        w, h, fps, frames, secs = _probe_video(source)
    else:
        from PIL import Image  # noqa: PLC0415

        with Image.open(source) as im:
            w, h = im.size
        fps, frames, secs = 0.0, 1, 0.0
    asked = float(req["scale"])
    scale = max(1.0, min(asked, math.sqrt(int(req["maxPixels"]) / (w * h))))
    scale = math.floor(scale * 100) / 100
    if scale < asked:
        log(job, f"scale {asked:g}x would pass 4K — {scale:g}x instead")
    emit({"id": job, "ev": "progress", "phase": "load", "step": 0, "steps": 1})
    config, files, device = _comfy_setup(req, job)
    log(job, f"ComfyUI · SeedVR2 · cuda:{device} · {w}x{h} → x{scale:g}"
             + (f" · {frames} frames @ {fps:g} fps" if video else ""))
    graph = comfy_backend.seedvr2_workflow(
        unet=os.path.basename(files["unet"]), vae=os.path.basename(files["vae"]),
        source=comfy_backend.stage_file(config, source, job), video=video,
        scale=scale, seed=int(req["seed"]),
    )
    status, step = _comfy_progress(job, 3)
    say = lambda m: log(job, m)  # noqa: E731
    if video:
        comfy_backend.render_file(config, graph, req["out"], say, step, status)
        ow, oh, ofps, oframes, osecs = _probe_video(req["out"])
        return {"path": req["out"], "width": ow, "height": oh, "scale": scale,
                "frames": oframes, "fps": ofps, "seconds": round(osecs, 3)}
    image = comfy_backend.render(config, graph, say, step, status)
    image.save(req["out"])
    return {"path": req["out"], "width": image.width, "height": image.height, "scale": scale}


def op_interpolate(req: dict[str, Any]) -> dict[str, Any]:
    """`multiplier` frames for each one of a clip (RIFE in ComfyUI): the same
    length at `multiplier` times the frame rate, its sound kept."""
    import comfy_backend  # noqa: PLC0415

    job, source, mult = req["id"], req["source"], int(req["multiplier"])
    if not os.path.isfile(source):
        raise RuntimeError(f"input is not a file: {source!r}")
    w, h, fps, frames, _secs = _probe_video(source)
    emit({"id": job, "ev": "progress", "phase": "load", "step": 0, "steps": 1})
    config, files, device = _comfy_setup(req, job)
    log(job, f"ComfyUI · RIFE · cuda:{device} · {w}x{h} · {frames} frames @ {fps:g} → {fps * mult:g} fps")
    graph = comfy_backend.interpolate_workflow(
        interp=os.path.basename(files["interp"]),
        source=comfy_backend.stage_file(config, source, job), multiplier=mult, fps=fps,
    )
    status, step = _comfy_progress(job, 2)
    comfy_backend.render_file(config, graph, req["out"], lambda m: log(job, m), step, status)
    _w, _h, ofps, oframes, osecs = _probe_video(req["out"])
    return {"path": req["out"], "frames": oframes, "fps": ofps, "seconds": round(osecs, 3)}


def op_mesh(req: dict[str, Any]) -> dict[str, Any]:
    """A picture of one thing as a textured 3D model (TRELLIS.2 in ComfyUI):
    a GLB of at most `faces` triangles."""
    import comfy_backend  # noqa: PLC0415

    job, source = req["id"], req["source"]
    if not os.path.isfile(source):
        raise RuntimeError(f"input is not a file: {source!r}")
    faces, texture = int(req["faces"]), int(req["texture"])
    emit({"id": job, "ev": "progress", "phase": "load", "step": 0, "steps": 1})
    config, files, device = _comfy_setup(req, job)
    log(job, f"ComfyUI · TRELLIS.2 · cuda:{device} · {faces} triangles · {texture} px textures")
    staged = comfy_backend.stage_file(config, source, job)
    status, step = _comfy_progress(job, 16)
    for frugal in (False, True):
        graph = comfy_backend.trellis2_workflow(
            **{role: os.path.basename(path) for role, path in files.items()},
            source=staged, faces=faces, texture=texture, seed=int(req["seed"]), frugal=frugal,
        )
        try:
            comfy_backend.render_file(config, graph, req["out"], lambda m: log(job, m), step, status, key="3d")
            break
        except RuntimeError as exc:
            # The mesh needs more than the shape did: again with less. ComfyUI still
            # has the sampled shape, so only the mesh is made anew.
            if frugal or not is_oom(exc):
                raise
            log(job, "the card ran out of memory — making a coarser mesh")
        comfy_backend.restage(config, source, staged)
    return {"path": req["out"], "faces": _glb_faces(req["out"]), "texture": texture}


def _glb_faces(path: str) -> int:
    """The triangles in a GLB, from its JSON header."""
    with open(path, "rb") as f:
        head = f.read(20)
        doc = json.loads(f.read(int.from_bytes(head[12:16], "little")))
    prims = [p for m in doc.get("meshes", []) for p in m["primitives"]]
    return sum(doc["accessors"][p["indices"]]["count"] // 3 for p in prims if "indices" in p)


def op_audio(req: dict[str, Any]) -> dict[str, Any]:
    """A soundtrack on its own: from a prompt, or scored to a clip it watches
    (MMAudio hears nothing, it sees). As long as the clip, else `seconds`."""
    job = req["id"]
    video = req.get("video") or ""
    seconds = float(req.get("seconds") or 8)
    if video and not FAKE:
        import av  # noqa: PLC0415

        with av.open(video) as c:
            seconds = float(c.duration or 0) / 1e6 or seconds
    emit({"id": job, "ev": "progress", "phase": "run", "step": 0, "steps": 1})
    generate_audio(
        req.get("prompt") or "", seconds, req["out"], req["model"], job,
        req.get("negative") or "", video,
    )
    return {"path": req["out"], "seconds": round(seconds, 3)}


_TOKENIZERS: dict[str, Any] = {}


def _tokenizer_for(spec: dict[str, Any], path: str):
    """The tokenizer that reads this model's prompts, loaded on its own.

    Kilobytes, not gigabytes: counting a prompt must not load a pipeline, and
    it must not disturb the one that is already resident. Cached per model
    because it is asked for on every keystroke."""
    key = f"{spec.get('id', '')}@{path}"
    hit = _TOKENIZERS.get(key)
    if hit is not None:
        return hit
    from transformers import AutoTokenizer  # noqa: PLC0415

    # A checkpoint's own directory, then its support files: an LTX-2 file
    # carries no tokenizer, but its prompt encoder is Gemma, whose tokenizer
    # ships in the support download beside the connectors.
    roots = [r for r in (path, spec.get("supportPath") or "") if r]
    local = next(
        (
            os.path.join(root, rel)
            for root in roots
            # `processor`: Qwen-Image 2.1 reads prompts with a Qwen3-VL
            # processor, whose tokenizer files live there.
            for rel in ("tokenizer", "text_encoder/tokenizer", "processor")
            if os.path.isdir(os.path.join(root, rel))
        ),
        "",
    )
    if local:
        tok = AutoTokenizer.from_pretrained(local)
    else:
        # A single-file checkpoint carries no tokenizer — the architecture's
        # reference repo does. Offline, so it answers only once that repo has
        # been fetched; the caller reports "unknown" rather than guessing.
        repo = spec.get("configRepo") or ""
        if not repo:
            raise RuntimeError("this model has no tokenizer on disk")
        tok = AutoTokenizer.from_pretrained(repo, subfolder="tokenizer")
    _TOKENIZERS[key] = tok
    return tok


def op_tokens(req: dict[str, Any]) -> dict[str, Any]:
    """How much of this prompt the model will actually read.

    The same question `_prompt_notice` answers after a render, asked before
    one — and answered with the model's OWN tokenizer rather than a word count,
    because "77 tokens" is not 77 words and the difference is exactly where a
    prompt gets cut.

    Two numbers and nothing else: what the prompt costs and what this model
    spends. The field above the input says which, and turns red when the first
    is larger than the second.
    """
    spec, prompt = req["model"], req.get("prompt") or ""
    tok = _tokenizer_for(spec, req.get("path") or "")
    limits = []
    own = int(getattr(tok, "model_max_length", 0) or 0)
    if 0 < own < 100_000:
        limits.append(own)
    try:
        import diffusers  # noqa: PLC0415

        cls = getattr(diffusers, spec.get("pipeline") or "", None)
        seq = _param_default(cls, "max_sequence_length") if cls else None
        if isinstance(seq, int) and seq > 0:
            limits.append(seq)
    except Exception:
        pass
    limit = min(limits) if limits else 0
    if not prompt.strip():
        return {"count": 0, "limit": limit}
    # Special tokens included: they occupy the budget, so a 77-token limit is
    # 75 of the user's words and a count that ignored them would promise room
    # that is not there.
    count = len(tok(prompt, truncation=False, add_special_tokens=True).input_ids)
    return {"count": count, "limit": limit}


# The ops that load weights onto a card — the only ones whose failure is a
# reason to give memory back.
RENDER_OPS = frozenset({"image", "speech", "video", "audio", "upscale", "interpolate", "mesh", "convert"})

OPS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "probe": op_probe,
    "tokens": op_tokens,
    "image": op_image,
    "speech": op_speech,
    "video": op_video,
    "audio": op_audio,
    "upscale": op_upscale,
    "interpolate": op_interpolate,
    "mesh": op_mesh,
    "convert": op_convert,
}


def _be_polite() -> None:
    """Run at low priority, so the machine stays usable while this works.

    A render is a background job by nature: it takes minutes, nobody watches
    it, and it must not make the desktop stutter. Niceness only costs time
    when something ELSE wants the CPU — which is exactly when you want it to.

    Three parts, each best-effort because none of them is worth failing over:
      * CPU niceness, so the compositor and the browser win any contest;
      * I/O niceness, because reading a 29 GB checkpoint saturates a disk and
        makes everything else feel broken while it does;
      * torch's CPU threads set to every PHYSICAL core but two, so the work
        goes as wide as the machine allows while the desktop keeps enough to
        stay responsive. Physical, not logical: two hyperthreads on one core
        share the vector units these kernels saturate, so counting them
        doubles the thread count for a few percent and costs more in
        contention than it gains.

    GPU work has no equivalent knob — CUDA has no process priority — so the
    display's share is protected by NOT taking its memory (see
    DISPLAY_RESERVE_BYTES) rather than by yielding compute.
    """
    try:
        os.nice(10)
    except Exception:
        pass
    try:
        # Best-effort class 2 (best-effort), priority 7 (lowest).
        subprocess.run(
            ["ionice", "-c", "2", "-n", "7", "-p", str(os.getpid())],
            check=False,
            capture_output=True,
        )
    except Exception:
        pass
    try:
        import torch as _t  # noqa: PLC0415

        _t.set_num_threads(_worker_threads())
    except Exception:
        pass


def _physical_cores() -> int:
    """Cores that can actually run a kernel at once, hyperthreads excluded.

    Read from the kernel's own topology, which is the only place that knows.
    Every fallback errs LOW rather than high: a thread count above the real
    core count is not slower by a little, it is slower by the cost of every
    context switch it causes.
    """
    try:
        seen = set()
        base = "/sys/devices/system/cpu"
        for name in os.listdir(base):
            if not name.startswith("cpu") or not name[3:].isdigit():
                continue
            topo = os.path.join(base, name, "topology")
            try:
                with open(os.path.join(topo, "core_id")) as fh:
                    core = fh.read().strip()
                with open(os.path.join(topo, "physical_package_id")) as fh:
                    pkg = fh.read().strip()
            except OSError:
                continue
            seen.add((pkg, core))
        if seen:
            return len(seen)
    except Exception:
        pass
    # No topology to read (a container, another OS): logical cores are an
    # upper bound, and halving them is the usual truth on anything with SMT.
    logical = os.cpu_count() or 2
    return max(1, logical // 2)


def _worker_threads() -> int:
    """How wide the CPU work may go: every physical core but two.

    Two is what the rest of the machine needs to stay usable — the compositor,
    the app's own window, the process feeding this one. Below four cores that
    would leave nothing, so the floor is one.
    """
    return max(1, _physical_cores() - 2)


def _watch_parent() -> None:
    """Die when the app dies.

    Closing stdin already ends the read loop, but only BETWEEN jobs — a worker
    halfway through a render is not reading stdin and would keep the card until
    it finished, or forever if it was waiting on something. This notices within
    a second whatever state it is in. Orphaned GPU memory is the failure being
    prevented: it is invisible, it survives the app, and the next launch runs
    out of memory for no reason the user can see.
    """
    import threading  # noqa: PLC0415

    original = os.getppid()

    def watch() -> None:
        while True:
            time.sleep(1.0)
            # Reparented (usually to init) means the parent is gone.
            if os.getppid() != original:
                os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


def main() -> int:
    # Nothing but protocol frames may reach stdout.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    # Let the allocator grow a segment instead of demanding one contiguous
    # block. A 24 GB card with 22 GB of weights on it is exactly the case
    # where a 2.8 GB allocation fails for want of contiguity rather than
    # space — which is what PyTorch's own OOM message recommends fixing.
    if not os.environ.get("PYTORCH_CUDA_ALLOC_CONF"):
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    _be_polite()
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("DIFFUSERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    _watch_parent()
    emit({"id": "boot", "ev": "ready", "fake": FAKE})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            emit({"id": "?", "ev": "error", "message": f"bad request: {exc}"})
            continue
        job = str(req.get("id", "?"))
        op = req.get("op")
        if op == "shutdown":
            unload()
            return 0
        if op == "unload":
            unload()
            emit({"id": job, "ev": "done"})
            continue
        handler = OPS.get(str(op))
        if handler is None:
            emit({"id": job, "ev": "error", "message": f"unknown op: {op}"})
            continue
        failed = ""
        try:
            payload = handler(req)
            emit({"id": job, "ev": "done", **payload})
        except Exception as exc:  # one bad job must not kill the worker
            traceback.print_exc(file=sys.stderr)
            failed = f"{type(exc).__name__}: {exc}"
            # stderr is only held in memory by the host, so a one-line error
            # on screen was all that survived. The innermost frames go to the
            # run log, which is where the next "IndexError" gets diagnosed.
            # Renders only: a prompt count fails routinely (a checkpoint with
            # no tokenizer on disk) and would bury the log in frames.
            if op in RENDER_OPS:
                for frame in traceback.extract_tb(exc.__traceback__)[-4:]:
                    log(job, f"  at {os.path.basename(frame.filename)}:"
                             f"{frame.lineno} {frame.name} — {(frame.line or '')[:120]}")
            # Same rule as the OOM ladder: the traceback pins every frame of
            # the failed job, and those frames pin its tensors. Unloading
            # inside this block frees nothing they hold, so the next job would
            # plan against a card still full of a dead run's activations.
            exc.__traceback__ = exc.__cause__ = exc.__context__ = None
        if failed:
            # Only a failed RENDER may have left a card full of a dead run's
            # tensors. A prompt count or a probe that fails touched no weights,
            # and unloading for one threw away the warm pipeline after every
            # render: the prompt boxes ask for counts while a job runs, the
            # worker answers them right after it, and a checkpoint with no
            # tokenizer on disk turned each answer into a full reload.
            # A failed line touched only the speech models: dropping those
            # keeps the warm video and image pipelines for the retry.
            if op in ("speech", "convert"):
                _speech_cache.clear()
                if not FAKE:
                    _release(None)
            elif op in RENDER_OPS:
                unload()
            emit({"id": job, "ev": "error", "message": failed})

    return 0


if __name__ == "__main__":
    sys.exit(main())

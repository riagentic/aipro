"""ComfyUI as a second renderer, for models diffusers cannot run well yet.

Krea 2 (Kroma) exists only as ComfyUI checkpoints; Wan 2.2, HunyuanVideo 1.5
and LTX-2.5 run here from ComfyUI's own float8/four-bit packaging, a third of
the download of the diffusers layouts and one card instead of two. Rather than
re-implement each architecture, the worker starts a private ComfyUI server and
hands it a workflow — the same node chain ComfyUI's own template uses.

Why a SERVER in a child process and not ComfyUI imported in-process:
  * ComfyUI parses `sys.argv` and pins its CUDA device at import time — both
    would fight the worker's own placement logic;
  * its memory manager and ours would each assume they own the card;
  * killing a process is the one teardown that returns every byte, which is
    what `stop()` and the OOM ladder need.

The child dies with the worker (PR_SET_PDEATHSIG), is reachable only on
loopback, loads no custom nodes and no API nodes, and keeps its database in
memory — it writes nothing outside the directories it is given.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Any, Callable

# How long a cold server may take to answer. Import + node registration is
# ~15 s here; the margin is for a first run compiling kernels.
BOOT_TIMEOUT_S = 180.0
# How long one render may go silent before it is called hung. Loading 25 GB
# from disk is the longest quiet stretch — minutes, not hours.
SILENCE_TIMEOUT_S = 900.0

# The user-facing quantisation choice, in ComfyUI's words. `auto` is resolved
# by fit in `weight_dtype`; nf4 has no ComfyUI equivalent and takes the
# closest thing that fits.
_DTYPE = {
    "fp8": "fp8_e4m3fn_fast",  # float8 weights AND float8 matmuls
    "fp8w": "fp8_e4m3fn",  # float8 storage, bf16 compute
    "nf4": "fp8_e4m3fn",
    "bf16": "default",
}

# The ComfyUI folder each workflow role is loaded from. A role not listed is a
# programming error, said at build time rather than as "file not found".
ROLE_FOLDER = {
    "unet": "diffusion_models",
    "high": "diffusion_models",
    "low": "diffusion_models",
    "clip": "text_encoders",
    "clip2": "text_encoders",
    "vae": "vae",
    "audio_vae": "vae",
    "clip_vision": "clip_vision",
    "upscaler": "latent_upscale_models",
    "lora_high": "loras",
    "lora_low": "loras",
    "interp": "frame_interpolation",
    "color_vae": "vae",
    "cutout": "background_removal",
}

# Wan's own default negative (from its config), used when CFG is real and the
# user left theirs empty.
WAN_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)

# LTX-2.5's published distilled schedule, and the refine pass after the x2
# latent upscale — both from Lightricks' ComfyUI template.
LTX25_STAGE1 = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
LTX25_STAGE2 = "0.85, 0.7250, 0.4219, 0.0"
LTX25_NEGATIVE = "pc game, console game, video game, cartoon, childish, ugly"

# Above this many steps Wan 2.2 drops the distill LoRAs and runs the full recipe.
WAN_DISTILL_MAX_STEPS = 8


@dataclass(frozen=True)
class Config:
    """Everything that, if it changes, needs a different server."""

    comfy_dir: str
    device: int
    reserve_gb: float
    work_dir: str
    model_dirs: tuple[tuple[str, str], ...]  # (comfy folder name, abs dir)


@dataclass
class Server:
    config: Config
    proc: subprocess.Popen
    port: int
    log_path: str


_server: Server | None = None


# --------------------------------------------------------------------------
# pure helpers


def weight_dtype(chosen: str, weights_bytes: int, usable_bytes: int) -> str:
    """ComfyUI's `weight_dtype` for the user's quantisation choice.

    Auto keeps bf16 only when the weights AND a 30% activation margin fit the
    card; otherwise float8 storage, which halves the footprint and keeps bf16
    compute — the arrangement closest to the original."""
    if chosen in _DTYPE:
        return _DTYPE[chosen]
    return "default" if weights_bytes * 1.3 <= usable_bytes else "fp8_e4m3fn"


def krea2_workflow(
    *,
    unet: str,
    clip: str,
    vae: str,
    dtype: str,
    prompt: str,
    negative: str,
    width: int,
    height: int,
    steps: int,
    cfg: float,
    seed: int,
    loras: list[tuple[str, float]] = (),
) -> dict[str, dict[str, Any]]:
    """ComfyUI's own Krea 2 turbo template, as an API-format graph.

    Shift 1.15 is not set here because the model class carries it. The
    negative is a zeroed-out positive unless real guidance (CFG > 1) was asked
    for WITH a negative prompt — at CFG 1 the negative is never evaluated."""
    use_negative = cfg > 1.0 and bool(negative.strip())
    g = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": dtype}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip, "type": "krea2", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["clip", 0]}},
        "neg": (
            {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["clip", 0]}}
            if use_negative
            else {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["pos", 0]}}
        ),
        "latent": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "sample": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["unet", 0],
                "positive": ["pos", 0],
                "negative": ["neg", 0],
                "latent_image": ["latent", 0],
            },
        },
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}},
        # Nothing else here varies per run, so a repeat of the same prompt and
        # seed is a ComfyUI cache hit that replays the previous run's file
        # list — files render_frames already deleted. A unique prefix makes
        # only this node re-run: the image is written again, not re-rendered.
        "out": {
            "class_type": "SaveImage",
            "inputs": {"images": ["decode", 0], "filename_prefix": f"aipro-{uuid.uuid4().hex[:8]}"},
        },
    }
    if loras:
        g["sample"]["inputs"]["model"] = _loras(g, ["unet", 0], list(loras), "u")
    return g


def model_paths_yaml(model_dirs: tuple[tuple[str, str], ...]) -> str:
    """An `extra_model_paths` file pointing ComfyUI at the app's own folders,
    so nothing is copied or linked into the ComfyUI tree. One folder may list
    several directories (ComfyUI reads them one per line)."""
    by_folder: dict[str, list[str]] = {}
    for folder, path in model_dirs:
        if path not in by_folder.setdefault(folder, []):
            by_folder[folder].append(path)
    lines = ["aipro:"]
    for folder, paths in by_folder.items():
        lines.append(f"  {folder}: {json.dumps(chr(10).join(paths))}")
    return "\n".join(lines) + "\n"


def model_dirs_for(files: dict[str, str], loras: list[str] = ()) -> tuple[tuple[str, str], ...]:
    """The (ComfyUI folder, directory) pairs a set of role files and LoRAs
    need — sorted, so the same files always make the same server config."""
    pairs = {(ROLE_FOLDER[role], os.path.dirname(path)) for role, path in files.items()}
    pairs |= {("loras", os.path.dirname(path)) for path in loras}
    return tuple(sorted(pairs))


def _loras(graph: dict[str, Any], model: list, loras: list[tuple[str, float]], prefix: str) -> list:
    """Chain LoRAs onto a MODEL output; returns the last link."""
    for i, (name, strength) in enumerate(loras):
        node = f"{prefix}lora{i}"
        graph[node] = {"class_type": "LoraLoaderModelOnly",
                       "inputs": {"model": model, "lora_name": name, "strength_model": strength}}
        model = [node, 0]
    return model


def _negative(graph: dict[str, Any], clip: list, positive: list, negative: str, cfg: float) -> list:
    """CFG 1 never evaluates the negative, so it is a zeroed positive then."""
    if cfg > 1.0 and negative.strip():
        graph["neg"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip}}
    else:
        graph["neg"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": positive}}
    return ["neg", 0]


def wan22_i2v_workflow(
    *,
    high: str,
    low: str,
    clip: str,
    vae: str,
    image: str,
    prompt: str,
    negative: str,
    width: int,
    height: int,
    frames: int,
    steps: int,
    cfg: float,
    seed: int,
    distill: tuple[str, str] | None,
    loras: list[tuple[str, float]] = (),
) -> dict[str, dict[str, Any]]:
    """ComfyUI's Wan 2.2 14B I2V template: two experts, the high-noise one for
    the first half of the schedule and the low-noise one for the rest.

    `distill` is the lightx2v (high, low) LoRA pair — 4 steps at CFG 1. Absent,
    the full recipe runs and the caller passes real guidance."""
    g: dict[str, dict[str, Any]] = {
        "high": {"class_type": "UNETLoader", "inputs": {"unet_name": high, "weight_dtype": "default"}},
        "low": {"class_type": "UNETLoader", "inputs": {"unet_name": low, "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip, "type": "wan", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "image": {"class_type": "LoadImage", "inputs": {"image": image}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["clip", 0]}},
    }
    neg = _negative(g, ["clip", 0], ["pos", 0], negative or WAN_NEGATIVE, cfg)
    experts = {}
    for name in ("high", "low"):
        model = _loras(g, [name, 0], [(distill[0 if name == "high" else 1], 1.0)] if distill else [], f"{name}_d")
        model = _loras(g, model, list(loras), f"{name}_u")
        g[f"{name}_shift"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": model, "shift": 5.0}}
        experts[name] = [f"{name}_shift", 0]
    g["cond"] = {"class_type": "WanImageToVideo", "inputs": {
        "positive": ["pos", 0], "negative": neg, "vae": ["vae", 0],
        "width": width, "height": height, "length": frames, "batch_size": 1,
        "start_image": ["image", 0]}}
    switch = max(1, steps // 2)
    common = {"noise_seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler",
              "scheduler": "simple", "positive": ["cond", 0], "negative": ["cond", 1]}
    g["sample"] = {"class_type": "KSamplerAdvanced", "inputs": {
        **common, "model": experts["high"], "add_noise": "enable", "latent_image": ["cond", 2],
        "start_at_step": 0, "end_at_step": switch, "return_with_leftover_noise": "enable"}}
    g["sample2"] = {"class_type": "KSamplerAdvanced", "inputs": {
        **common, "model": experts["low"], "add_noise": "disable", "latent_image": ["sample", 0],
        "start_at_step": switch, "end_at_step": 10000, "return_with_leftover_noise": "disable"}}
    g["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sample2", 0], "vae": ["vae", 0]}}
    g["out"] = {"class_type": "PreviewImage", "inputs": {"images": ["decode", 0]}}
    return g


def hunyuan15_i2v_workflow(
    *,
    unet: str,
    clip: str,
    clip2: str,
    vae: str,
    clip_vision: str,
    image: str,
    prompt: str,
    negative: str,
    width: int,
    height: int,
    frames: int,
    steps: int,
    cfg: float,
    seed: int,
    shift: float = 7.0,
    loras: list[tuple[str, float]] = (),
) -> dict[str, dict[str, Any]]:
    """ComfyUI's HunyuanVideo 1.5 I2V template: Qwen2.5-VL + ByT5 read the
    prompt, SigLIP reads the start image, shift 7 on the schedule."""
    g: dict[str, dict[str, Any]] = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "clip": {"class_type": "DualCLIPLoader", "inputs": {
            "clip_name1": clip, "clip_name2": clip2, "type": "hunyuan_video_15", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "vision": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": clip_vision}},
        "image": {"class_type": "LoadImage", "inputs": {"image": image}},
        "seen": {"class_type": "CLIPVisionEncode", "inputs": {
            "clip_vision": ["vision", 0], "image": ["image", 0], "crop": "center"}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["clip", 0]}},
    }
    neg = _negative(g, ["clip", 0], ["pos", 0], negative, cfg)
    model = _loras(g, ["unet", 0], list(loras), "u")
    g["shift"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": model, "shift": shift}}
    g["cond"] = {"class_type": "HunyuanVideo15ImageToVideo", "inputs": {
        "positive": ["pos", 0], "negative": neg, "vae": ["vae", 0],
        "width": width, "height": height, "length": frames, "batch_size": 1,
        "start_image": ["image", 0], "clip_vision_output": ["seen", 0]}}
    g["sample"] = {"class_type": "KSampler", "inputs": {
        "model": ["shift", 0], "seed": seed, "steps": steps, "cfg": cfg,
        "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
        "positive": ["cond", 0], "negative": ["cond", 1], "latent_image": ["cond", 2]}}
    g["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}}
    g["out"] = {"class_type": "PreviewImage", "inputs": {"images": ["decode", 0]}}
    return g


def ltx25_i2v_workflow(
    *,
    unet: str,
    clip: str,
    vae: str,
    audio_vae: str,
    upscaler: str,
    image: str,
    prompt: str,
    negative: str,
    width: int,
    height: int,
    frames: int,
    fps: int,
    seed: int,
    loras: list[tuple[str, float]] = (),
) -> dict[str, dict[str, Any]]:
    """Lightricks' LTX-2.5 image-to-video template, distilled, two stages.

    Stage one samples picture AND sound together at half size on the eight
    published sigmas; the video half is upscaled x2 in latent space and refined
    in three more steps with the sound carried over; then both are decoded.
    CFG is 1 throughout (distilled), so the negative is only a zeroed input."""
    g: dict[str, dict[str, Any]] = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip, "type": "ltxv", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "audio_vae": {"class_type": "VAELoader", "inputs": {"vae_name": audio_vae}},
        "upscaler": {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": upscaler}},
        "image": {"class_type": "LoadImage", "inputs": {"image": image}},
        "prep": {"class_type": "LTXVPreprocess", "inputs": {"image": ["image", 0], "img_compression": 18}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["clip", 0]}},
        "negtext": {"class_type": "CLIPTextEncode", "inputs": {
            "text": negative or LTX25_NEGATIVE, "clip": ["clip", 0]}},
        "cond": {"class_type": "LTXVConditioning", "inputs": {
            "positive": ["pos", 0], "negative": ["negtext", 0], "frame_rate": float(fps)}},
    }
    model = _loras(g, ["unet", 0], list(loras), "u")
    g["guide"] = {"class_type": "LTXVDualCFGGuider", "inputs": {
        "model": model, "positive": ["cond", 0], "negative": ["cond", 1], "video_cfg": 1.0, "audio_cfg": 1.0}}
    g["sampler"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}}
    # Stage one: half size, picture and sound.
    g["latent"] = {"class_type": "EmptyLTXVLatentVideo", "inputs": {
        "width": width // 2, "height": height // 2, "length": frames, "batch_size": 1}}
    g["first"] = {"class_type": "LTXVImgToVideoInplace", "inputs": {
        "vae": ["vae", 0], "image": ["prep", 0], "latent": ["latent", 0], "strength": 0.7, "bypass": False}}
    g["sound"] = {"class_type": "LTXVEmptyLatentAudio", "inputs": {
        "frames_number": frames, "frame_rate": int(fps), "batch_size": 1, "audio_vae": ["audio_vae", 0]}}
    g["av"] = {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["first", 0], "audio_latent": ["sound", 0]}}
    g["noise"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
    g["sigmas"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": LTX25_STAGE1}}
    g["sample"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["noise", 0], "guider": ["guide", 0], "sampler": ["sampler", 0],
        "sigmas": ["sigmas", 0], "latent_image": ["av", 0]}}
    g["split"] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["sample", 0]}}
    # Stage two: x2 in latent space, the start frame re-imposed, three steps.
    g["up"] = {"class_type": "LTXVLatentUpsampler", "inputs": {
        "samples": ["split", 0], "upscale_model": ["upscaler", 0], "vae": ["vae", 0]}}
    g["second"] = {"class_type": "LTXVImgToVideoInplace", "inputs": {
        "vae": ["vae", 0], "image": ["prep", 0], "latent": ["up", 0], "strength": 1.0, "bypass": False}}
    g["av2"] = {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["second", 0], "audio_latent": ["split", 1]}}
    g["noise2"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": (seed + 1) % (2**53)}}
    g["sigmas2"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": LTX25_STAGE2}}
    g["sample2"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["noise2", 0], "guider": ["guide", 0], "sampler": ["sampler", 0],
        "sigmas": ["sigmas2", 0], "latent_image": ["av2", 0]}}
    g["split2"] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["sample2", 0]}}
    g["decode"] = {"class_type": "VAEDecodeTiled", "inputs": {
        "samples": ["split2", 0], "vae": ["vae", 0], "tile_size": 512, "overlap": 64,
        "temporal_size": 64, "temporal_overlap": 16}}
    g["hear"] = {"class_type": "LTXVAudioVAEDecode", "inputs": {"samples": ["split2", 1], "audio_vae": ["audio_vae", 0]}}
    g["out"] = {"class_type": "PreviewImage", "inputs": {"images": ["decode", 0]}}
    g["audio_out"] = {"class_type": "PreviewAudio", "inputs": {"audio": ["hear", 0]}}
    return g


def _source(g: dict[str, dict[str, Any]], source: str, video: bool) -> list:
    """Load the staged input; returns its frames. A video's sound and frame
    rate stay on `parts` (outputs 1 and 2) for the video it becomes."""
    if not video:
        g["load"] = {"class_type": "LoadImage", "inputs": {"image": source}}
        return ["load", 0]
    g["load"] = {"class_type": "LoadVideo", "inputs": {"file": source}}
    g["parts"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["load", 0]}}
    return ["parts", 0]


def _save_video(g: dict[str, dict[str, Any]], frames: list, fps: float | list) -> None:
    """Frames back into an MP4 (H.264) with the source's sound."""
    g["video"] = {"class_type": "CreateVideo", "inputs": {
        "images": frames, "fps": fps, "audio": ["parts", 1]}}
    g["save"] = {"class_type": "SaveVideo", "inputs": {
        "video": ["video", 0], "filename_prefix": "aipro/video", "format": "mp4", "format.codec": "h264"}}


def seedvr2_workflow(
    *, unet: str, vae: str, source: str, video: bool, scale: float, seed: int,
) -> dict[str, dict[str, Any]]:
    """SeedVR2 as ComfyUI's own blueprint wires it: resize by `scale`
    (lanczos), pad, encode (tiled), sample ONE step, decode, then align with
    the resized input and match its colour (lab). A video samples in temporal
    chunks sized to the free VRAM, crossfaded where they meet."""
    tiles = {"tile_size": 512, "overlap": 128, "temporal_size": 64, "temporal_overlap": 8}
    g: dict[str, dict[str, Any]] = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
    }
    frames = _source(g, source, video)
    g["resize"] = {"class_type": "ResizeImageMaskNode", "inputs": {
        "input": frames, "resize_type": "scale by multiplier",
        "resize_type.multiplier": float(scale), "scale_method": "lanczos"}}
    g["prep"] = {"class_type": "SeedVR2Preprocess", "inputs": {"resized_images": ["resize", 0]}}
    g["encode"] = {"class_type": "VAEEncodeTiled", "inputs": {"pixels": ["prep", 0], "vae": ["vae", 0], **tiles}}
    latent = ["encode", 0]
    if video:
        g["chunk"] = {"class_type": "SeedVR2TemporalChunk", "inputs": {
            "latent": latent, "temporal_overlap": 0, "chunking_mode": "auto"}}
        latent = ["chunk", 0]
    g["cond"] = {"class_type": "SeedVR2Conditioning", "inputs": {"model": ["unet", 0], "vae_conditioning": latent}}
    g["sample"] = {"class_type": "KSampler", "inputs": {
        "model": ["unet", 0], "positive": ["cond", 0], "negative": ["cond", 1], "latent_image": latent,
        "seed": seed, "steps": 1, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}}
    sampled = ["sample", 0]
    if video:
        g["merge"] = {"class_type": "SeedVR2TemporalMerge", "inputs": {
            "latents": sampled, "temporal_overlap": ["chunk", 1]}}
        sampled = ["merge", 0]
    g["decode"] = {"class_type": "VAEDecodeTiled", "inputs": {"samples": sampled, "vae": ["vae", 0], **tiles}}
    g["post"] = {"class_type": "SeedVR2PostProcessing", "inputs": {
        "images": ["decode", 0], "original_resized_images": ["resize", 0], "color_correction_method": "lab"}}
    if video:
        _save_video(g, ["post", 0], ["parts", 2])
    else:
        g["out"] = {"class_type": "PreviewImage", "inputs": {"images": ["post", 0]}}
    return g


def interpolate_workflow(*, interp: str, source: str, multiplier: int, fps: float) -> dict[str, dict[str, Any]]:
    """`multiplier` frames for each one (RIFE / FILM), played `multiplier`
    times faster — the same clip, the same length, smoother."""
    g: dict[str, dict[str, Any]] = {
        "interp_model": {"class_type": "FrameInterpolationModelLoader", "inputs": {"model_name": interp}},
    }
    frames = _source(g, source, True)
    g["interp"] = {"class_type": "FrameInterpolate", "inputs": {
        "interp_model": ["interp_model", 0], "images": frames, "multiplier": int(multiplier)}}
    _save_video(g, ["interp", 0], float(fps) * multiplier)
    return g


def trellis2_workflow(
    *, unet: str, vae: str, color_vae: str, clip_vision: str, cutout: str,
    source: str, faces: int, texture: int, seed: int, frugal: bool = False,
) -> dict[str, dict[str, Any]]:
    """TRELLIS.2 as ComfyUI's own template wires it: cut the thing out, sample
    its rough shape (32³), its fine shape (512, then 1024) and its colours,
    then make a mesh of it — closed, remeshed, thinned to `faces`,
    unwrapped and painted with colour, metal, roughness and normal maps.

    `frugal` remeshes on a coarser grid and thins the raw shape first: half the
    GPU memory, for a shape with a large surface (knitted wool). Both are needed:
    the grid's cells fill the memory at 768³, the raw triangles in each at 512³."""
    g: dict[str, dict[str, Any]] = {}

    def add(name: str, cls: str, **inputs: Any) -> list:
        g[name] = {"class_type": cls, "inputs": inputs}
        return [name, 0]

    def sample(name: str, given: str, latent: list, steps: int, cfg: float,
               rescale: float = 0.0, until: float = 0.0, shift: float = 0.0, scheduler: str = "normal") -> list:
        # Guidance only for the first part of the schedule (`until`), rescaled: the model's published recipe.
        model = ["unet", 0]
        if cfg > 1:
            model = add(name + "_cfg", "CFGOverride", model=model, cfg=1.0, start_percent=until, end_percent=1.0)
            model = add(name + "_rescale", "RescaleCFG", model=model, multiplier=rescale)
        if shift:
            model = add(name + "_shift", "ModelSamplingSD3", model=model, shift=shift)
        return add(name, "KSampler", model=model, positive=[given, 0], negative=[given, 1], latent_image=latent,
                   seed=seed, steps=steps, cfg=cfg, sampler_name="euler", scheduler=scheduler, denoise=1.0)

    image = _source(g, source, False)
    mask = add("mask", "RemoveBackground", image=image,
               bg_removal_model=add("cutout", "LoadBackgroundRemovalModel", bg_removal_name=cutout))
    crop = add("crop", "ImageCropToMask", images=image, masks=mask, width=1024, height=1024,
               pad_factor=1.1, grow_mask=0, background="#000000")
    add("unet", "UNETLoader", unet_name=unet, weight_dtype="default")
    shape_vae = add("vae", "VAELoader", vae_name=vae)
    paint_vae = add("color_vae", "VAELoader", vae_name=color_vae)
    add("cond", "Trellis2Conditioning", image=crop,
        clip_vision_model=add("vision", "CLIPVisionLoader", clip_name=clip_vision))
    pos, neg = ["cond", 0], ["cond", 1]

    rough = sample("rough", "cond", add("empty", "EmptyTrellis2LatentStructure", batch_size=1),
                   12, 7.5, rescale=0.7, until=0.667, shift=5.0)
    voxel = add("voxel", "VaeDecodeStructureTrellis2", samples=rough, vae=shape_vae, resolution="32")
    add("stage", "Trellis2ShapeStage", positive=pos, negative=neg, voxel=voxel)
    shape = sample("shape", "stage", ["stage", 2], 20, 7.5, rescale=0.5, until=0.769)
    add("finer", "Trellis2UpsampleStage", positive=pos, negative=neg, shape_latent=shape,
        vae=shape_vae, target_resolution=1024)
    fine = sample("fine", "finer", ["finer", 2], 12, 7.5, rescale=0.5, until=0.769, scheduler="simple")
    add("tint", "Trellis2TextureStage", positive=pos, negative=neg, shape_latent=fine)
    colour = sample("colour", "tint", ["tint", 2], 12, 1.0)

    solid = add("solid", "VaeDecodeShapeTrellis", samples=fine, vae=shape_vae)
    painted = add("painted", "VaeDecodeTextureTrellis", samples=colour, vae=paint_vae, shape_subdivides=["solid", 1])
    whole = add("holes", "FillHoles", mesh=solid, max_perimeter=0.03, weld_epsilon_rel=1e-5,
                max_vertices=16, fill_chains=False)
    whole = add("remesh", "RemeshMesh", mesh=whole, resolution=512 if frugal else 768, sign_mode="udf", band=1.0, project_back=0.9,
                fix_poles=False, smooth_iters=3, drop_small_components=0.01, precluster_max_verts=1_500_000 if frugal else 20_000_000, **{
                    "sign_mode.qef": False, "sign_mode.drop_inverted_components": True,
                    "sign_mode.drop_enclosed_components": True})
    low = add("thin", "DecimateMesh", mesh=whole, target_face_count=int(faces), placement_mode="qem", **{
        "placement_mode.line_quadric_weight": 0.0, "placement_mode.feature_edge_quadric_weight": 0.0,
        "placement_mode.feature_edge_min_dihedral_deg": 30.0, "placement_mode.clamp_v_to_edge": True})
    low = add("unwrap", "UnwrapMesh", mesh=low, segmenter="pec", resolution=int(texture), padding=4, weld_distance=0.0)
    low = add("smooth", "MeshSmoothNormals", mesh=low, crease_angle=180.0)
    add("bake", "BakeTextureFromVoxel", mesh=low, voxel_colors=painted, texture_size=int(texture), reference_mesh=solid)
    normals = add("normals", "BakeNormalMapFromMesh", low_poly=low, high_poly=whole, resolution=int(texture),
                  cage_distance=0.01, ignore_backfaces=True)
    done = add("dress", "ApplyTextureToMesh", mesh=low, base_color=["bake", 0], metallic=["bake", 1],
               roughness=["bake", 2], normal_map=normals)
    add("save", "SaveGLB", mesh=done, filename_prefix="aipro/mesh")
    return g


def sample_steps(graph: dict[str, Any]) -> dict[str, int]:
    """How many steps each sampling node runs, in graph order — the progress
    bar spans all of them, so a two-stage render counts as one run."""
    out: dict[str, int] = {}
    for name, node in graph.items():
        cls, inp = node["class_type"], node["inputs"]
        if cls == "KSampler":
            out[name] = int(inp["steps"])
        elif cls == "KSamplerAdvanced":
            out[name] = int(min(inp["end_at_step"], inp["steps"]) - inp["start_at_step"])
        elif cls == "SamplerCustomAdvanced":
            sig = graph[inp["sigmas"][0]]["inputs"].get("sigmas", "")
            out[name] = max(1, len(str(sig).split(",")) - 1)
    return out


def server_args(config: Config, port: int, yaml_path: str) -> list[str]:
    w = config.work_dir
    return [
        sys.executable, os.path.join(config.comfy_dir, "main.py"),
        "--listen", "127.0.0.1",
        "--port", str(port),
        "--cuda-device", str(config.device),
        "--reserve-vram", f"{config.reserve_gb:.1f}",
        "--extra-model-paths-config", yaml_path,
        "--output-directory", os.path.join(w, "output"),
        "--temp-directory", w,
        "--input-directory", os.path.join(w, "input"),
        "--user-directory", os.path.join(w, "user"),
        "--database-url", "sqlite:///:memory:",
        "--disable-auto-launch",
        "--disable-all-custom-nodes",
        "--disable-api-nodes",
        "--dont-print-server",
        "--preview-method", "none",
        # ComfyUI would otherwise page-lock up to 90% of system RAM for its
        # offload buffers. Locked pages cannot be swapped, so on a shared
        # desktop that is how every other app gets squeezed out.
        "--disable-pinned-memory",
    ]


# --------------------------------------------------------------------------
# process lifecycle


def _die_with_parent() -> None:
    """Runs in the child before exec: SIGKILL it when the worker goes, however
    the worker goes — a crash or a cancel must not orphan a card's worth of
    weights."""
    try:
        import ctypes  # noqa: PLC0415

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except Exception:
        pass


def _free_port() -> int:
    with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(port: int, path: str, timeout: float = 5.0) -> Any:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return json.loads(r.read())


def _tail(path: str, n: int = 12) -> str:
    try:
        with open(path, errors="replace") as f:
            return " | ".join(line.strip() for line in f.readlines()[-n:] if line.strip())
    except OSError:
        return ""


def freeze(on: bool) -> None:
    """Hold the server where it is (its weights stay on the card), or let
    it go on: a pause, for a render the worker cannot step itself."""
    if _server is not None and _server.proc.poll() is None:
        os.kill(_server.proc.pid, signal.SIGSTOP if on else signal.SIGCONT)


def running() -> bool:
    return _server is not None and _server.proc.poll() is None


def stop() -> bool:
    """End the server and with it every byte it holds. True if one was running."""
    global _server
    server, _server = _server, None
    if server is None:
        return False
    if server.proc.poll() is None:
        server.proc.terminate()
        try:
            server.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.proc.kill()
            server.proc.wait(timeout=10)
    return True


def ensure(config: Config, log: Callable[[str], None]) -> Server:
    """A running server for this config — the warm one, or a fresh one."""
    global _server
    if _server is not None and _server.config == config and _server.proc.poll() is None:
        return _server
    if stop():
        log("ComfyUI restarted for a different card or model set")
    for sub in ("output", "input", "user"):
        os.makedirs(os.path.join(config.work_dir, sub), exist_ok=True)
    yaml_path = os.path.join(config.work_dir, "extra_model_paths.yaml")
    with open(yaml_path, "w") as f:
        f.write(model_paths_yaml(config.model_dirs))
    port = _free_port()
    log_path = os.path.join(config.work_dir, "comfyui.log")
    log(f"starting ComfyUI on cuda:{config.device} (keeps {config.reserve_gb:.1f} GB free)")
    with open(log_path, "w") as out:
        proc = subprocess.Popen(
            server_args(config, port, yaml_path),
            cwd=config.comfy_dir,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            preexec_fn=_die_with_parent if sys.platform == "linux" else None,
            # Its own process group, so a Ctrl-C meant for the app's terminal
            # reaches the app and not straight into a half-written render.
            start_new_session=True,
        )
    t0 = time.monotonic()
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"ComfyUI exited on start (code {proc.returncode}): {_tail(log_path)}")
        try:
            _get(port, "/system_stats", timeout=2.0)
            break
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            pass
        if time.monotonic() - t0 > BOOT_TIMEOUT_S:
            proc.kill()
            raise RuntimeError(f"ComfyUI did not answer within {BOOT_TIMEOUT_S:.0f} s: {_tail(log_path)}")
        time.sleep(0.5)
    log(f"ComfyUI ready in {time.monotonic() - t0:.1f} s")
    _server = Server(config, proc, port, log_path)
    return _server


# --------------------------------------------------------------------------
# one render


# What the bar says while a loader node runs.
_STATUS = {
    "unet": "loading the denoiser", "high": "loading the high-noise expert",
    "low": "loading the low-noise expert", "clip": "loading the text encoder",
    "vae": "loading the VAE", "audio_vae": "loading the audio VAE",
    "vision": "loading the image encoder", "upscaler": "loading the upscaler",
    "pos": "reading the prompt", "cond": "encoding the start frame",
    "first": "encoding the start frame", "up": "upscaling x2",
    "decode": "decoding", "hear": "decoding the sound",
    "parts": "reading the video", "encode": "encoding", "interp_model": "loading the model",
    "interp": "making the new frames", "post": "matching the colour", "save": "writing the file",
    "mask": "cutting it out", "color_vae": "loading the colour VAE", "voxel": "the rough shape",
    "solid": "the fine shape", "painted": "its colours", "remesh": "making the mesh", "thin": "thinning the mesh",
    "unwrap": "unwrapping", "bake": "painting", "normals": "painting the relief",
}


async def _run(
    server: Server,
    graph: dict[str, Any],
    on_step: Callable[[int, int], None],
    on_status: Callable[[str], None],
) -> dict[str, Any]:
    """Submit one graph, relay its progress, return its outputs by node."""
    import aiohttp  # noqa: PLC0415 — ComfyUI's own dependency

    client = uuid.uuid4().hex
    base = f"http://127.0.0.1:{server.port}"
    # Every sampling node feeds ONE bar: a node's steps count after the ones
    # before it, so two stages (or two experts) read as one run.
    steps = sample_steps(graph)
    total = sum(steps.values()) or 1
    offsets, acc = {}, 0
    for name, n in steps.items():
        offsets[name] = acc
        acc += n
    async with aiohttp.ClientSession() as http:
        async with http.ws_connect(f"ws://127.0.0.1:{server.port}/ws?clientId={client}", heartbeat=30) as ws:
            async with http.post(f"{base}/prompt", json={"prompt": graph, "client_id": client}) as r:
                body = await r.json(content_type=None)
                if r.status != 200:
                    # A graph rejected before it runs: a missing file, a bad
                    # input. The node errors say which.
                    detail = body.get("node_errors") or body.get("error") or body
                    raise RuntimeError(f"ComfyUI rejected the workflow: {json.dumps(detail)[:300]}")
                prompt_id = body["prompt_id"]
            while True:
                try:
                    msg = await ws.receive(timeout=SILENCE_TIMEOUT_S)
                except asyncio.TimeoutError:
                    raise RuntimeError(
                        f"ComfyUI went silent for {SILENCE_TIMEOUT_S:.0f} s: {_tail(server.log_path)}"
                    ) from None
                if msg.type != aiohttp.WSMsgType.TEXT:
                    if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.ERROR):
                        raise RuntimeError(f"ComfyUI went away mid-render: {_tail(server.log_path)}")
                    continue  # binary preview frames — disabled, but harmless
                event = json.loads(msg.data)
                kind, data = event.get("type"), event.get("data") or {}
                if data.get("prompt_id") not in (None, prompt_id):
                    continue
                if kind == "executing":
                    node = data.get("node")
                    if node is None:
                        break  # the graph finished
                    if node in steps:
                        on_status("sampling")
                    elif node in _STATUS:
                        on_status(_STATUS[node])
                elif kind == "progress" and data.get("node") in steps:
                    node = data["node"]
                    done = min(int(data["value"]), steps[node])
                    on_step(offsets[node] + done, total)
                elif kind == "execution_error":
                    raise RuntimeError(
                        f"{data.get('exception_type', 'ComfyUI error')}: "
                        f"{str(data.get('exception_message', '')).strip()[:300]}"
                    )
                elif kind == "execution_interrupted":
                    raise RuntimeError("ComfyUI interrupted the render")
        async with http.get(f"{base}/history/{prompt_id}") as r:
            history = (await r.json(content_type=None)).get(prompt_id) or {}
    return history.get("outputs") or {}


def _files(server: Server, outputs: dict[str, Any], node: str, key: str) -> list[str]:
    """Absolute paths of what an output node wrote: Preview* nodes to the
    temp directory, SaveImage to the output one — both under `work_dir`."""
    items = (outputs.get(node) or {}).get(key) or []
    return [
        os.path.join(server.config.work_dir, it.get("type", "temp"), it.get("subfolder", ""), it["filename"])
        for it in items
    ]


def stage_file(config: Config, path: str, tag: str) -> str:
    """Copy a file where LoadImage / LoadVideo read, named uniquely; returns
    the name (deleted with the render's other files)."""
    name = f"aipro-{tag}-{uuid.uuid4().hex[:8]}{os.path.splitext(path)[1].lower()}"
    restage(config, path, name)
    return name


def restage(config: Config, path: str, name: str) -> None:
    """The file under a name it had: a graph run again finds its earlier
    nodes' results only when their inputs are the same."""
    os.makedirs(os.path.join(config.work_dir, "input"), exist_ok=True)
    shutil.copyfile(path, os.path.join(config.work_dir, "input", name))


def render_file(
    config: Config,
    graph: dict[str, Any],
    to: str,
    log: Callable[[str], None],
    on_step: Callable[[int, int], None],
    on_status: Callable[[str], None],
    key: str = "images",
) -> str:
    """Run a graph that ends in `save` (SaveVideo; SaveGLB, whose `key` is
    "3d"); its file moves to `to`.
    The staged input goes too."""
    server = ensure(config, log)
    written: list[str] = []
    try:
        outputs = asyncio.run(_run(server, graph, on_step, on_status))
        written += _files(server, outputs, "save", key)
        if not written:
            raise RuntimeError("ComfyUI finished without a file")
        shutil.move(written.pop(0), to)
        return to
    finally:
        load = graph.get("load", {}).get("inputs", {})
        staged = str(load.get("file") or load.get("image") or "")
        if staged.startswith("aipro-"):
            written.append(os.path.join(config.work_dir, "input", staged))
        for path in written:
            with contextlib.suppress(OSError):
                os.remove(path)


def stage_image(config: Config, image: Any, tag: str) -> str:
    """Put a PIL image where LoadImage reads, named uniquely; returns the name."""
    name = f"aipro-{tag}-{uuid.uuid4().hex[:8]}.png"
    os.makedirs(os.path.join(config.work_dir, "input"), exist_ok=True)
    image.save(os.path.join(config.work_dir, "input", name))
    return name


def render(
    config: Config,
    graph: dict[str, Any],
    log: Callable[[str], None],
    on_step: Callable[[int, int], None],
    on_status: Callable[[str], None],
):
    """Run one graph and return the image as a PIL image. The file ComfyUI
    wrote is deleted once read — the app saves its own copy."""
    frames, _audio = render_frames(config, graph, log, on_step, on_status)
    if not frames:
        raise RuntimeError("ComfyUI finished without an image")
    return frames[0]


def render_frames(
    config: Config,
    graph: dict[str, Any],
    log: Callable[[str], None],
    on_step: Callable[[int, int], None],
    on_status: Callable[[str], None],
    audio_to: str = "",
) -> tuple[list, str | None]:
    """Run one graph; return every frame of `out` as PIL images, and — when
    the graph has an `audio_out` node and `audio_to` is given — its sound,
    moved to `audio_to`. Everything ComfyUI wrote is deleted once read, the
    staged input images included."""
    from PIL import Image  # noqa: PLC0415

    server = ensure(config, log)
    written: list[str] = []
    try:
        outputs = asyncio.run(_run(server, graph, on_step, on_status))
        paths = _files(server, outputs, "out", "images")
        written += paths
        audio = _files(server, outputs, "audio_out", "audio")
        written += audio
        frames = []
        for path in paths:
            with Image.open(path) as im:
                frames.append(im.convert("RGB"))
        sound = None
        if audio and audio_to:
            shutil.move(audio[0], audio_to)
            written.remove(audio[0])
            sound = audio_to
        return frames, sound
    finally:
        for node in graph.values():
            staged = str(node["inputs"].get("image") or node["inputs"].get("file") or "")
            if node["class_type"] in ("LoadImage", "LoadVideo") and staged.startswith("aipro-"):
                written.append(os.path.join(config.work_dir, "input", staged))
        for path in written:
            with contextlib.suppress(OSError):
                os.remove(path)

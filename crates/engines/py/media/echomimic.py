"""Lip-sync: EchoMimic V3, driven from the audio we already rendered.

Every other video model here is deaf — it invents a mouth from the text prompt,
which is why a clip kept "talking" after the line ended. This one takes the
speech waveform as conditioning, so the mouth follows the words.

The inference stack is upstream's own (Apache-2.0, vendored verbatim under
`vendor/echomimic/src` at a pinned commit) because the checkpoint is not a
diffusers class: `WanTransformerAudioMask3DModel` is a Wan transformer with
audio cross-attention bolted on, and the base ships in Wan's native layout.
Reimplementing that from the weights would be guesswork; calling their code is
not. This module is the adapter — everything here is the glue our engine needs,
and nothing here is a copy of theirs.

Layout it expects, all of which the downloader already places:
  <base>/                      Wan2.1-Fun-V1.1-1.3B-InP, native layout
  <talk>/echomimicv3-flash-pro transformer weights that add the audio path
  <wav2vec>/                   chinese-wav2vec2-base, the audio encoder
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any, Callable

_VENDOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor", "echomimic")

# Upstream imports itself as `src.*`. Putting the vendor root on the path is
# what makes those imports resolve without rewriting 300 KB of their code — a
# rewrite that would have to be redone on every upgrade.
if _VENDOR not in sys.path:
    sys.path.insert(0, _VENDOR)


# The reference script keeps these as loose functions in its entry point rather
# than in an importable module, so they are re-stated here against the same
# contract. Behaviour is upstream's; the comments are ours.


def _sample_size(width: int, height: int, budget: tuple[int, int]) -> tuple[int, int]:
    """Fit the frame inside the pixel budget, on the 16-pixel grid the patch
    embedding needs. Aspect ratio is preserved."""
    area = width * height
    budget_area = budget[0] * budget[1]
    if budget_area < area:
        ratio = math.sqrt(area / budget[0] / budget[1])
        w = width / ratio // 16 * 16
        h = height / ratio // 16 * 16
    else:
        w = width // 16 * 16
        h = height // 16 * 16
    return int(h), int(w)


# Attention over the whole clip at once, so cost grows with frames AND pixels.
# Without flash-attn installed this falls back to torch's math kernel, which
# materialises the score matrix — so the ceiling is real and sharp. Measured on
# a 24 GB card, with ~15 GB already held by the weights: 93 frames at 720p
# (~46k tokens) renders, and the allocation scales with the token count —
# 52k asked for 8.2 GB, 50k for 7.7 GB, against ~6.3 GB free. 32k leaves the
# attention around 5 GB, which fits with room to spare.
_TOKEN_BUDGET = 32_000


def _fit_attention(h: int, w: int, frames: int, log: Callable[[str], None]):
    """Shrink the frame, never the line.

    A longer line needs more frames, and frames are not negotiable — cutting
    them would cut words off. Resolution is, so that is what gives. Both stay on
    the 16-pixel grid the patch embedding needs.
    """
    latent = max(1, (frames - 1) // 4 + 1)
    tokens = latent * (h // 16) * (w // 16)
    if tokens <= _TOKEN_BUDGET:
        return h, w
    scale = (_TOKEN_BUDGET / tokens) ** 0.5
    new_h = max(16, int(h * scale) // 16 * 16)
    new_w = max(16, int(w * scale) // 16 * 16)
    log(
        f"{frames} frames at {w}x{h} needs {tokens // 1000}k tokens; "
        f"rendering {new_w}x{new_h} to fit the card"
    )
    return new_h, new_w


def _frame_subject(image, log: Callable[[str], None]):
    """Crop to the face when it is a small part of the picture.

    The model animates a face it can find; in a snapshot where the head is a
    tenth of the frame and the rest is grass, there is almost nothing of it to
    move. Measured on one such photo, with the same audio and settings: framed
    as shot the mouth tracked the speech at -0.17 (i.e. not at all), cropped to
    the head, +0.37. Cropping is the difference between working and not.

    Both cascades run and the largest box wins — the human detector fires on
    cat fur often enough that picking by size is more reliable than picking by
    which one answered.
    """
    import os as _os  # noqa: PLC0415

    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    try:
        arr = np.array(image)[:, :, ::-1]
        gray = cv2.equalizeHist(cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY))
        boxes = []
        for name in (
            "haarcascade_frontalcatface_extended.xml",
            "haarcascade_frontalface_default.xml",
        ):
            path = _os.path.join(cv2.data.haarcascades, name)
            if not _os.path.exists(path):
                continue
            found = cv2.CascadeClassifier(path).detectMultiScale(
                gray, scaleFactor=1.05, minNeighbors=4, minSize=(64, 64)
            )
            boxes.extend([tuple(int(v) for v in b) for b in found])
        if not boxes:
            log("no face found; using the picture as framed")
            return image
        x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
        if w * h >= 0.20 * image.width * image.height:
            return image  # already a close-up

        # Room for the chin and a little chest, which is what the mouth moves against.
        pad = 1.9
        cx, cy = x + w / 2, y + h / 2 + h * 0.15
        half = max(w, h) * pad / 2
        left = max(0, int(cx - half))
        top = max(0, int(cy - half))
        right = min(image.width, int(cx + half))
        bottom = min(image.height, int(cy + half))
        if right - left < 64 or bottom - top < 64:
            return image
        share = (w * h) / max(1, (right - left) * (bottom - top))
        log(
            f"face is {w * h * 100 // (image.width * image.height)}% of the picture; "
            f"framing on it ({right - left}x{bottom - top}, face now {int(share * 100)}%)"
        )
        return image.crop((left, top, right, bottom))
    except Exception as exc:
        log(f"kept the original framing: {exc}")
        return image


def _loudness_norm(audio, sr: int = 16000, lufs: float = -23.0):
    """Normalise to broadcast loudness. The model was trained on levelled
    audio, so a quiet take otherwise under-drives the mouth."""
    import pyloudnorm as pyln  # noqa: PLC0415

    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(audio)
    if abs(loudness) > 100:  # silence: leave it alone rather than amplify noise
        return audio
    return pyln.normalize.loudness(audio, loudness, lufs)


def _audio_embed(samples, extractor, encoder, video_length: int, sr: int = 16000):
    """Waveform -> per-frame embeddings, one stack per transformer layer."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from einops import rearrange  # noqa: PLC0415

    feature = np.squeeze(extractor(samples, sampling_rate=sr).input_values)
    feature = torch.from_numpy(feature).float().unsqueeze(0)
    # Each encoder layer's output, recorded by hook. transformers 4 returned
    # them as `hidden_states[1:]`; 5 collects them in a decorator on the stock
    # `forward`, which upstream's subclass overrides — so they come back None.
    # A hook sees the same tensors under either (the post-norm encoder: no
    # final norm after the last layer), and does not touch vendored code.
    layers: list = []

    def keep(_module, _args, output):
        layers.append(output[0] if isinstance(output, tuple) else output)

    handles = [
        layer.register_forward_hook(keep) for layer in encoder.encoder.layers
    ]
    try:
        with torch.no_grad():
            encoder(feature, seq_len=int(video_length), output_hidden_states=True)
    finally:
        for h in handles:
            h.remove()
    emb = torch.stack(layers, dim=1).squeeze(0)
    return rearrange(emb, "b s d -> s b d").cpu().detach()


class Loaded:
    """One resident model set, keyed so a repeat run skips the weight load."""

    def __init__(self, key: str, pipeline: Any, encoder: Any, extractor: Any, vae: Any):
        self.key = key
        self.pipeline = pipeline
        self.encoder = encoder
        self.extractor = extractor
        self.vae = vae


_current: Loaded | None = None


def release() -> bool:
    """Hand the card back. Returns whether anything was actually held.

    Same care the main engine takes: accelerate's offload hooks keep the last
    submodule resident, so dropping the reference alone leaves gigabytes behind.
    """
    global _current
    if _current is None:
        return False
    pipe = _current.pipeline
    _current = None
    try:
        import gc  # noqa: PLC0415

        import torch  # noqa: PLC0415

        free_hooks = getattr(pipe, "maybe_free_model_hooks", None)
        if callable(free_hooks):
            free_hooks()
        for name in ("transformer", "text_encoder", "vae", "clip_image_encoder"):
            comp = getattr(pipe, name, None)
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
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass
    return True


def _build(base: str, talk: str, wav2vec: str, dtype, log: Callable[[str], None]) -> Loaded:
    import torch  # noqa: PLC0415
    from omegaconf import OmegaConf  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415
    from transformers import AutoTokenizer, Wav2Vec2FeatureExtractor  # noqa: PLC0415

    from src.fm_solvers_unipc import FlowUniPCMultistepScheduler  # noqa: PLC0415
    from src.pipeline_wan_fun_inpaint_audio_2512 import (  # noqa: PLC0415
        WanFunInpaintAudioPipeline,
    )
    from src.utils import filter_kwargs  # noqa: PLC0415
    from src.wan_image_encoder import CLIPModel  # noqa: PLC0415
    from src.wan_text_encoder import WanT5EncoderModel  # noqa: PLC0415
    from src.wan_transformer3d_audio_2512 import (  # noqa: PLC0415
        WanTransformerAudioMask3DModel,
    )
    from src.wan_vae import AutoencoderKLWan  # noqa: PLC0415
    from src.wav2vec2 import Wav2Vec2Model  # noqa: PLC0415

    # Upstream's config.yaml names where each component sits inside the base
    # model. It is three lines of paths, so it lives here rather than as a
    # fourteenth file to keep in sync.
    config = OmegaConf.create({
        "transformer_additional_kwargs": {
            "transformer_subpath": "./",
            "dict_mapping": {"in_dim": "in_channels", "dim": "hidden_size"},
        },
        "vae_kwargs": {
            "vae_subpath": "Wan2.1_VAE.pth",
            "temporal_compression_ratio": 4,
            "spatial_compression_ratio": 8,
        },
        "text_encoder_kwargs": {
            "text_encoder_subpath": "models_t5_umt5-xxl-enc-bf16.pth",
            "tokenizer_subpath": "google/umt5-xxl",
            "text_length": 512,
            "vocab": 256384,
            "dim": 4096,
            "dim_attn": 4096,
            "dim_ffn": 10240,
            "num_heads": 64,
            "num_layers": 24,
            "num_buckets": 32,
            "shared_pos": False,
            "dropout": 0.0,
        },
        "scheduler_kwargs": {
            "num_train_timesteps": 1000,
            "shift": 1,  # Flow_UniPC wants 1, not the 5.0 the Flow sampler uses
            "use_dynamic_shifting": False,
            "base_shift": 0.5,
            "max_shift": 1.15,
            "base_image_seq_len": 256,
            "max_image_seq_len": 4096,
        },
        "image_encoder_kwargs": {
            "image_encoder_subpath":
                "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
        },
    })

    log("loading the audio encoder")
    encoder = Wav2Vec2Model.from_pretrained(wav2vec, local_files_only=True).to("cpu")
    encoder.feature_extractor._freeze_parameters()
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(wav2vec, local_files_only=True)

    log("loading the lip-sync transformer")
    transformer = WanTransformerAudioMask3DModel.from_pretrained(
        os.path.join(base, config["transformer_additional_kwargs"]["transformer_subpath"]),
        transformer_additional_kwargs=OmegaConf.to_container(
            config["transformer_additional_kwargs"]
        ),
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
    )

    # The base gives the architecture; these weights give it the audio path.
    weights = os.path.join(talk, "echomimicv3-flash-pro", "diffusion_pytorch_model.safetensors")
    if not os.path.exists(weights):
        weights = os.path.join(talk, "transformer", "diffusion_pytorch_model.safetensors")
    if not os.path.exists(weights):
        raise RuntimeError(f"no EchoMimic transformer weights under {talk}")
    state = load_file(weights)
    state = state.get("state_dict", state)
    missing, unexpected = transformer.load_state_dict(state, strict=False)
    log(f"lip-sync weights: {len(missing)} missing, {len(unexpected)} unexpected")
    # Every audio layer coming back "missing" means the checkpoint did not fit
    # the architecture — the model would run and animate nothing.
    if any("audio" in k for k in missing):
        raise RuntimeError(
            "the lip-sync weights do not match the base model — audio layers are unfilled"
        )

    log("loading vae, text and image encoders")
    vae = AutoencoderKLWan.from_pretrained(
        os.path.join(base, config["vae_kwargs"]["vae_subpath"]),
        additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
    ).to(dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(base, config["text_encoder_kwargs"]["tokenizer_subpath"])
    )
    text_encoder = WanT5EncoderModel.from_pretrained(
        os.path.join(base, config["text_encoder_kwargs"]["text_encoder_subpath"]),
        additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"]),
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
    ).eval()
    clip_image_encoder = CLIPModel.from_pretrained(
        os.path.join(base, config["image_encoder_kwargs"]["image_encoder_subpath"])
    ).to(dtype).eval()

    # Upstream's loaders fall back to a float32 build whenever their
    # `low_cpu_mem_usage` path fails — and it fails on diffusers 0.39, which
    # moved `load_model_dict_into_meta`. A float32 T5-XXL is 22 GB instead of
    # 11 GB, which is exactly enough to run a 24 GB card out of memory before
    # the first step. Ask for the dtype, then insist on it.
    for name, module in (
        ("transformer", transformer),
        ("text encoder", text_encoder),
        ("vae", vae),
        ("image encoder", clip_image_encoder),
    ):
        actual = next(module.parameters()).dtype
        if actual != dtype:
            log(f"{name} loaded as {actual}, casting to {dtype}")
            module.to(dtype)

    scheduler = FlowUniPCMultistepScheduler(
        **filter_kwargs(
            FlowUniPCMultistepScheduler,
            OmegaConf.to_container(config["scheduler_kwargs"]),
        )
    )

    pipeline = WanFunInpaintAudioPipeline(
        transformer=transformer,
        vae=vae,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        scheduler=scheduler,
        clip_image_encoder=clip_image_encoder,
    )
    del state
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return Loaded(f"{base}|{talk}|{wav2vec}", pipeline, encoder, extractor, vae)


def load(base: str, talk: str, wav2vec: str, dtype, log: Callable[[str], None]) -> Loaded:
    """Resident across runs — 27 GB of weights is not worth reloading."""
    global _current
    key = f"{base}|{talk}|{wav2vec}"
    if _current is not None and _current.key == key:
        return _current
    # Released, not just dropped: a previous set under offload hooks keeps
    # its last component on the card, and the new build would load beside it.
    release()
    _current = _build(base, talk, wav2vec, dtype, log)
    return _current


def generate(
    loaded: Loaded,
    image_path: str,
    audio_path: str,
    prompt: str,
    negative: str,
    *,
    width: int,
    height: int,
    fps: int,
    max_frames: int,
    steps: int,
    guidance: float,
    audio_guidance: float,
    audio_scale: float,
    seed: int,
    offload: bool,
    log: Callable[[str], None],
    on_step: Callable[[int, int], None] | None = None,
    device: str = "",
) -> list:
    """Render frames whose mouth follows `audio_path`. Returns PIL images.

    The clip is cut to the audio, not to a requested length: the whole point is
    that the two agree, and a frame past the end of the line is a frame with
    nothing to sync to.
    """
    import librosa  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    from src.utils import get_image_to_video_latent2  # noqa: PLC0415

    # The card the caller chose (the emptiest), never just the first one.
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = loaded.pipeline

    # 1.3 B, but the T5-XXL text encoder beside it is not small. Offloading
    # keeps the set inside one card instead of spilling.
    if offload:
        # Name the order components are used in. Without it accelerate has no
        # sequence to walk and the text encoder — 11 GB of T5-XXL, by far the
        # largest part — stays on the card through the whole sample, leaving
        # the transformer nowhere to put its attention.
        pipeline.model_cpu_offload_seq = (
            "text_encoder->clip_image_encoder->transformer->vae"
        )
        pipeline.enable_model_cpu_offload(device=device)
    else:
        pipeline.to(device)
    for target in (getattr(pipeline, "vae", None),):
        for name in ("enable_tiling", "enable_slicing"):
            fn = getattr(target, name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass

    # Same flattening as the engine's `flat_rgb`: an RGBA still is laid on
    # white, not stripped of its alpha.
    src = Image.open(image_path)
    if src.mode in ("RGBA", "LA") or "transparency" in src.info:
        rgba = src.convert("RGBA")
        src = Image.alpha_composite(Image.new("RGBA", rgba.size, (255,) * 4), rgba)
    ref = _frame_subject(src.convert("RGB"), log)
    duration = librosa.get_duration(path=audio_path)

    # The latent grid is coarse in time: frame counts must sit on
    # k*ratio + 1 or the temporal decoder has nothing to land on.
    ratio = loaded.vae.config.temporal_compression_ratio
    frames = min(int(duration * fps), max_frames)
    frames = (int((frames - 1) // ratio) * ratio + 1) if frames != 1 else 1
    frames = max(ratio + 1, frames)
    log(f"{duration:.2f}s of speech -> {frames} frames @ {fps} fps")

    samples, sr = librosa.load(audio_path, sr=16000)
    samples = _loudness_norm(samples, sr)
    samples = samples[: int(frames / fps * sr)]

    dtype = next(pipeline.transformer.parameters()).dtype
    embeds = _audio_embed(samples, loaded.extractor, loaded.encoder, frames, sr=16000)
    embeds = embeds.to(device=device, dtype=dtype)

    # Each frame attends to a 5-frame window of audio centred on itself, which
    # is what stops the mouth reacting a beat late.
    offsets = torch.arange(5) - 2
    centres = torch.arange(0, frames, 1).unsqueeze(1) + offsets.unsqueeze(0)
    centres = torch.clamp(centres, min=0, max=embeds.shape[0] - 1)
    embeds = embeds[centres].unsqueeze(0).to(device=device)

    sample_h, sample_w = _sample_size(ref.width, ref.height, (height, width))
    sample_h, sample_w = _fit_attention(sample_h, sample_w, frames, log)
    video, mask, clip_image = get_image_to_video_latent2(
        ref, None, video_length=frames, sample_size=[sample_h, sample_w]
    )

    if on_step is not None:
        def callback(_pipe, step, _t, kw):
            on_step(step + 1, steps)
            return kw
    else:
        callback = None

    log(f"lip-sync {sample_w}x{sample_h}, {steps} steps")
    out = pipeline(
        # The text is already encoded above; passing both is refused.
        prompt,
        num_frames=frames,
        negative_prompt=negative,
        audio_embeds=embeds,
        audio_scale=audio_scale,
        ip_mask=None,
        use_un_ip_mask=False,
        height=sample_h,
        width=sample_w,
        generator=torch.Generator(device="cpu").manual_seed(seed),
        neg_scale=1.0,
        neg_steps=0,
        use_dynamic_cfg=False,
        use_dynamic_acfg=False,
        guidance_scale=guidance,
        audio_guidance_scale=audio_guidance,
        num_inference_steps=steps,
        video=video,
        mask_video=mask,
        clip_image=clip_image,
        cfg_skip_ratio=0,
        shift=5.0,
        callback_on_step_end=callback,
    ).videos

    # (batch, channel, frame, height, width) floats in 0..1 -> PIL frames.
    clip = out[0][:, :frames]
    clip = clip.permute(1, 2, 3, 0).float().clamp(0, 1).mul(255).byte().cpu().numpy()
    return [Image.fromarray(f) for f in clip]

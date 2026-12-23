//! The model catalog — pure data, no I/O.
//!
//! Every entry was verified against the live Hugging Face API: the repo exists, is NOT gated (no token,
//! no licence click-through — the app must run out of the box), ships a complete `diffusers` layout
//! (`model_index.json` + every declared subfolder), and fits 1x24 GB or 2x24 GB Blackwell with the
//! engine's quantisation ladder (nvfp4 -> fp8 -> bf16 + CPU offload).
//!
//! `deny` prefixes drop files that are duplicates or documentation: a repo-root single-file checkpoint
//! that repeats `transformer/`, sample galleries, and alternate formats (.bin/.gguf/...) filtered
//! globally by [`SKIP_EXT`].

use std::collections::BTreeMap;
use std::sync::LazyLock;

use aipro_contract::ModelKind::{Audio, I2v, Speech, T2i};
use aipro_contract::Precision::{Bf16, Fp8, Fp32, Nvfp4};
use aipro_contract::{Backend, CheckpointFamily, ModelKind, ModelRole, ModelSpec, Precision};
use serde::{Deserialize, Serialize};

/// Alternate serialisations of weights we already download as safetensors.
pub const SKIP_EXT: &[&str] = &[".bin", ".pth", ".ckpt", ".msgpack", ".onnx", ".gguf", ".h5"];

pub use aipro_contract::Tier;

/// A [`ModelSpec`] plus what aipro downloads of it and how it is labelled.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct CatalogEntry {
    #[serde(flatten)]
    pub spec: ModelSpec,
    /// Paths (or path prefixes) never downloaded — duplicates and galleries.
    pub deny: Vec<String>,
    /// Paths denied by EXACT name, where a prefix would take too much: a repo shipping `x.safetensors`,
    /// its `.index.json` AND the shards offers the same weights twice — the unsharded copy can go, but a
    /// prefix would take the index with it and break the sharded load that remains.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deny_exact: Option<Vec<String>>,
    /// The ONLY paths downloaded, when set: for repos that are a shelf rather than a model (an allow list
    /// stays right when the shelf grows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub only: Option<Vec<String>>,
    /// Why this cannot run here; absent when it can. On the spec, not buried in the note, so a row that
    /// knows it cannot run says so instead of looking selectable and failing at render time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unsupported: Option<String>,
    /// Extensions kept despite [`SKIP_EXT`]: a repo whose ONLY weights are `.pth`/`.bin` says so here
    /// rather than silently downloading no weights at all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep: Option<Vec<String>>,
    /// A user-supplied checkpoint only: the architecture its own tensors say it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_family: Option<CheckpointFamily>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<Tier>,
    /// ComfyUI models only: the workflow's files by the role it gives each (`unet`, `clip`, `vae`, …).
    /// A bare path is this entry's own file; `<id>:<path>` is a companion's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comfy_files: Option<BTreeMap<String, String>>,
}

/// A catalogue row as written: `'static` data, built into a [`CatalogEntry`] once. Absent fields are
/// those of [`D`]; `size_gb` is rounded to whole bytes.
pub(crate) struct Def {
    pub id: &'static str,
    kind: ModelKind,
    name: &'static str,
    repo: &'static str,
    revision: &'static str,
    pipeline: &'static str,
    config_repo: Option<&'static str>,
    backend: Option<Backend>,
    params: &'static str,
    precision: Precision,
    single_file_name: Option<&'static str>,
    license: &'static str,
    size_gb: f64,
    vram_gb: f64,
    streams: bool,
    multi_gpu: bool,
    audio_driven: Option<bool>,
    audio_guidance: Option<f64>,
    audio_scale: Option<f64>,
    companions: Option<&'static [&'static str]>,
    role: Option<ModelRole>,
    uncensored: Option<bool>,
    max_pixels: u64,
    min_pixels: Option<u64>,
    size_multiple: u64,
    steps: u64,
    guidance: f64,
    sec_per_mp_step: f64,
    fps: Option<u64>,
    frame_multiple: Option<u64>,
    max_frames: Option<u64>,
    note: &'static str,
    deny: &'static [&'static str],
    deny_exact: Option<&'static [&'static str]>,
    only: Option<&'static [&'static str]>,
    unsupported: Option<&'static str>,
    keep: Option<&'static [&'static str]>,
    tier: Option<Tier>,
    comfy_files: &'static [(&'static str, &'static str)],
}

const D: Def = Def {
    id: "",
    kind: T2i,
    name: "",
    repo: "",
    revision: "main",
    pipeline: "",
    config_repo: None,
    backend: None,
    params: "",
    precision: Bf16,
    single_file_name: None,
    license: "",
    size_gb: 0.0,
    vram_gb: 0.0,
    streams: false,
    multi_gpu: false,
    audio_driven: None,
    audio_guidance: None,
    audio_scale: None,
    companions: None,
    role: None,
    uncensored: None,
    max_pixels: 0,
    min_pixels: None,
    size_multiple: 1,
    steps: 1,
    guidance: 0.0,
    sec_per_mp_step: 0.0,
    fps: None,
    frame_multiple: None,
    max_frames: None,
    note: "",
    deny: &[],
    deny_exact: None,
    only: None,
    unsupported: None,
    keep: None,
    tier: None,
    comfy_files: &[],
};

const COMFY: Option<Backend> = Some(Backend::Comfy);
const BEST: Option<Tier> = Some(Tier::BestQuality);

const T2I: &[Def] = &[
    Def {
        id: "z-image-turbo",
        name: "Z-Image Turbo",
        repo: "Tongyi-MAI/Z-Image-Turbo",
        pipeline: "ZImagePipeline",
        params: "6B",
        precision: Fp32,
        license: "Apache-2.0",
        size_gb: 32.7,
        // 32.7 GB on disk is float32; it loads as bfloat16 and quantises to float8, which is what has to
        // fit — measured from the repo's own tensor headers, not divided down from the download size.
        vram_gb: 13.0,
        max_pixels: 1_600_000,
        size_multiple: 32,
        steps: 8,
        guidance: 1.0,
        sec_per_mp_step: 0.32,
        role: Some(ModelRole::Image),
        uncensored: Some(false),
        deny: &["assets/"],
        tier: Some(Tier::Fastest),
        note: "Fastest — 8 steps, photoreal, comfortable on one card.",
        ..D
    },
    Def {
        id: "chroma1-hd",
        name: "Chroma1 HD",
        repo: "lodestones/Chroma1-HD",
        pipeline: "ChromaPipeline",
        params: "8.9B",
        license: "Apache-2.0",
        size_gb: 27.5,
        vram_gb: 17.0,
        max_pixels: 2_100_000,
        size_multiple: 16,
        steps: 26,
        guidance: 4.0,
        sec_per_mp_step: 0.50,
        role: Some(ModelRole::Image),
        uncensored: Some(true),
        // The repo-root single-file checkpoint duplicates `transformer/`.
        deny: &["Chroma1-HD.safetensors", "images/"],
        tier: Some(Tier::Balanced),
        note: "Balanced — unrestricted FLUX-class detail at 1080p, one card.",
        ..D
    },
    Def {
        id: "qwen-image-2512",
        name: "Qwen-Image 2512",
        repo: "Qwen/Qwen-Image-2512",
        pipeline: "QwenImagePipeline",
        params: "20B",
        license: "Apache-2.0",
        size_gb: 57.7,
        vram_gb: 36.0,
        streams: true,
        multi_gpu: true,
        max_pixels: 1_800_000,
        size_multiple: 32,
        steps: 30,
        guidance: 4.0,
        sec_per_mp_step: 1.10,
        role: Some(ModelRole::Image),
        uncensored: Some(false),
        tier: BEST,
        note: "Highest fidelity and the only one that renders text reliably.",
        ..D
    },
    // A new architecture, not a 2512 refresh: a 7B single-stream DiT read by Qwen3-VL-8B, with its own
    // RGBA VAE (16x, so a 32 px grid). A third of 2512's weights, so bf16 fits: the transformer on one
    // card, the encoder on the other. CFG is optional — the authors' default is 1 (off).
    Def {
        id: "qwen-image-21",
        name: "Qwen-Image 2.1",
        repo: "Qwen/Qwen-Image-2.1",
        pipeline: "QwenImage21Pipeline",
        params: "7B",
        license: "Qwen Research (non-commercial)",
        size_gb: 33.1,
        vram_gb: 17.0,
        multi_gpu: true,
        // Native at 2048x2048; every published aspect is ~4.2 MP. Below ~1 MP it falls apart (garbled sign
        // text at 480p, clean at 1080p on the same seed), so small sizes render at 1 MP and downscale.
        max_pixels: 4_200_000,
        min_pixels: Some(1_000_000),
        size_multiple: 32,
        steps: 40,
        guidance: 1.0,
        // Measured: 2.14 s/step at 1088x1920, fp8, warm (2026-09-24).
        sec_per_mp_step: 1.02,
        role: Some(ModelRole::Image),
        uncensored: Some(false),
        tier: BEST,
        note: "Newest Qwen — native 2K, sharp text, transparent (RGBA) output. Research licence: not for \
               commercial use.",
        ..D
    },
    Def {
        id: "kroma",
        name: "Kroma (Krea 2)",
        repo: "lodestones/Kroma",
        revision: "b921d45c0f2c33ab753a32e32a5fe34eb790344c",
        // diffusers has no Krea 2 pipeline; ComfyUI does, natively.
        backend: COMFY,
        pipeline: "krea2",
        params: "13B",
        license: "Krea 2 Community License",
        size_gb: 25.6,
        // bf16 is 25.6 GB — more than one card; cast to float8 at load (13 GB) it fits one with room.
        vram_gb: 13.0,
        max_pixels: 2_100_000,
        size_multiple: 16,
        // Turbo-distilled: the README's 8–12 steps, CFG 1.0–1.5.
        steps: 10,
        guidance: 1.0,
        sec_per_mp_step: 0.6,
        role: Some(ModelRole::Image),
        uncensored: Some(true),
        companions: Some(&["krea2-support"]),
        // A shelf of eleven checkpoints (310 GB); this is the one that is the model.
        only: Some(&["kroma-v0.3-turbo.safetensors"]),
        comfy_files: &[
            ("unet", "kroma-v0.3-turbo.safetensors"),
            ("clip", "krea2-support:text_encoders/qwen3vl_4b_bf16.safetensors"),
            ("vae", "krea2-support:vae/qwen_image_vae.safetensors"),
        ],
        tier: BEST,
        note: "Uncensored Krea 2 fine-tune, 10 steps. Runs through ComfyUI. Krea 2 Community Licence.",
        ..D
    },
];

/// LTX-2.3, from its authors, in the precision it was published in. Three entries, one repo pair: the
/// two float8 files share a repo, so each entry denies the other's file by exact name rather than
/// fetching 59 GB to use half. Single-file checkpoints, loaded like a dropped-in one. Every number is
/// the LTX-2 family's own, shared with the checkpoint reader (`checkpoint.rs`).
const LTX2_SHARED: Def = Def {
    kind: I2v,
    pipeline: "LTX2ImageToVideoPipeline",
    config_repo: Some("Lightricks/LTX-2"),
    params: "22B",
    license: "LTX-2 Community License",
    companions: Some(&["ltx2-support"]),
    multi_gpu: true,
    max_pixels: 1_400_000,
    size_multiple: 32,
    sec_per_mp_step: 0.35,
    fps: Some(25),
    frame_multiple: Some(8),
    max_frames: Some(241),
    role: Some(ModelRole::Video),
    uncensored: Some(true),
    deny: &["media/"],
    ..D
};

/// What every HunyuanVideo 1.5 denoiser borrows from its support download.
const fn hunyuan15(unet: &'static str) -> [(&'static str, &'static str); 5] {
    [
        ("unet", unet),
        ("clip", "hunyuan15-support:split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"),
        ("clip2", "hunyuan15-support:split_files/text_encoders/byt5_small_glyphxl_fp16.safetensors"),
        ("vae", "hunyuan15-support:split_files/vae/hunyuanvideo15_vae_fp16.safetensors"),
        ("clip_vision", "hunyuan15-support:split_files/clip_vision/sigclip_vision_patch14_384.safetensors"),
    ]
}

const WAN22_HIGH: &str = "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors";
const WAN22_LOW: &str = "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors";
const HUNYUAN15_720P: &str =
    "split_files/diffusion_models/hunyuanvideo1.5_720p_i2v_cfg_distilled_fp8_scaled.safetensors";
const HUNYUAN15_480P: &str =
    "split_files/diffusion_models/hunyuanvideo1.5_480p_i2v_step_distilled_fp8_scaled.safetensors";
const LTX25_FILES: [(&str, &str); 5] = [
    ("unet", "diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors"),
    ("clip", "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"),
    ("vae", "vae/ltx-2.5-video-vae-bf16.safetensors"),
    ("audio_vae", "vae/ltx-2.5-audio-vae-bf16.safetensors"),
    ("upscaler", "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"),
];

const I2V: &[Def] = &[
    Def {
        id: "wan22-i2v-a14b",
        kind: I2v,
        name: "Wan 2.2 I2V A14B",
        repo: "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        revision: "ee6f4a40737a995bf5818954cfce6d59443b0f04",
        // The two experts in float8 as ComfyUI packages them: 29 GB instead of the 102 GB float32
        // diffusers layout, and ComfyUI loads one expert at a time, so the pair runs on ONE card.
        backend: COMFY,
        pipeline: "wan22-i2v",
        params: "2x14B MoE",
        precision: Fp8,
        license: "Apache-2.0",
        size_gb: 28.6,
        vram_gb: 16.0,
        max_pixels: 921_600, // 1280x720
        size_multiple: 16,
        // The lightx2v distill LoRAs: 4 steps at CFG 1. More than 8 steps drops them and runs the full
        // recipe (CFG 3.5, experts split at half way).
        steps: 4,
        guidance: 1.0,
        sec_per_mp_step: 0.95, // measured: 4 steps, 720p x 81 frames, 283 s
        fps: Some(16),
        frame_multiple: Some(4),
        max_frames: Some(81), // ~5 s per pass — longer clips are stitched
        role: Some(ModelRole::Video),
        uncensored: Some(true),
        companions: Some(&["wan22-support", "wan22-lightning"]),
        only: Some(&[WAN22_HIGH, WAN22_LOW]),
        comfy_files: &[
            ("high", WAN22_HIGH),
            ("low", WAN22_LOW),
            ("clip", "wan22-support:split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
            ("vae", "wan22-support:split_files/vae/wan_2.1_vae.safetensors"),
            ("lora_high", "wan22-lightning:wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors"),
            ("lora_low", "wan22-lightning:wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors"),
        ],
        tier: BEST,
        note: "The most lifelike people and motion of any open model, and the largest NSFW LoRA scene. 4 steps \
               with the lightx2v distill; 16 fps.",
        ..D
    },
    Def {
        id: "hunyuan15-i2v-720p",
        kind: I2v,
        name: "HunyuanVideo 1.5 I2V 720p",
        repo: "Comfy-Org/HunyuanVideo_1.5_repackaged",
        revision: "1405a2b738c29b890cf6d03fc038d8d3e92eeed7",
        backend: COMFY,
        pipeline: "hunyuan15-i2v",
        params: "8.3B",
        precision: Fp8,
        license: "Tencent Hunyuan Community License",
        size_gb: 8.33,
        vram_gb: 10.0,
        max_pixels: 921_600,
        size_multiple: 16,
        // CFG-distilled: one pass per step, the authors' 50 steps and shift 7.
        steps: 50,
        guidance: 1.0,
        sec_per_mp_step: 0.65, // measured: 50 steps, 720p x 121 frames, 61 min
        fps: Some(24),
        frame_multiple: Some(4),
        max_frames: Some(121),
        role: Some(ModelRole::Video),
        uncensored: Some(true),
        companions: Some(&["hunyuan15-support"]),
        only: Some(&[HUNYUAN15_720P]),
        comfy_files: &hunyuan15(HUNYUAN15_720P),
        tier: BEST,
        note: "Sharp 720p at 24 fps, 5 s per pass, on one card. Handles adult content without add-ons. Slow: \
               about an hour per 5 s at 50 steps.",
        ..D
    },
    Def {
        id: "hunyuan15-i2v-480p-fast",
        kind: I2v,
        name: "HunyuanVideo 1.5 I2V 480p fast",
        repo: "Comfy-Org/HunyuanVideo_1.5_repackaged",
        revision: "1405a2b738c29b890cf6d03fc038d8d3e92eeed7",
        backend: COMFY,
        pipeline: "hunyuan15-i2v",
        params: "8.3B",
        precision: Fp8,
        license: "Tencent Hunyuan Community License",
        size_gb: 8.34,
        vram_gb: 10.0,
        max_pixels: 407_040, // 848x480
        size_multiple: 16,
        // Step-distilled: 8 steps at CFG 1 (12 for a little more detail).
        steps: 8,
        guidance: 1.0,
        sec_per_mp_step: 0.35, // measured: 8 steps, 480p x 121 frames, 138 s
        fps: Some(24),
        frame_multiple: Some(4),
        max_frames: Some(121),
        role: Some(ModelRole::Video),
        uncensored: Some(true),
        companions: Some(&["hunyuan15-support"]),
        only: Some(&[HUNYUAN15_480P]),
        comfy_files: &hunyuan15(HUNYUAN15_480P),
        tier: Some(Tier::Fastest),
        note: "The quick draft: 8 steps at 480p, 24 fps. Shares its text encoder and VAE with the 720p model.",
        ..D
    },
    Def {
        id: "ltx25-distilled",
        kind: I2v,
        name: "LTX-2.5 22B distilled",
        repo: "Lightricks/LTX-2.5",
        revision: "5e6e71018ee1756ed329b697a7b4aedc934dfce9",
        // diffusers runs 2.5 only as a modular pipeline and cannot read the four-bit file; ComfyUI runs
        // Lightricks' own template on it natively.
        backend: COMFY,
        pipeline: "ltx25",
        params: "22B",
        precision: Nvfp4,
        license: "LTX-2 Community License",
        size_gb: 36.9,
        vram_gb: 19.0,
        max_pixels: 921_600,
        // Stage one renders at half size, and its latent grid is 32 px.
        size_multiple: 64,
        // The published 8-sigma distilled schedule, then a 3-step refine at full size after the x2 latent
        // upscale. Fixed by the schedule, not a dial.
        steps: 8,
        guidance: 1.0,
        sec_per_mp_step: 0.11, // measured: 8+3 steps, 720p x 121 frames, 94 s
        fps: Some(24),
        frame_multiple: Some(8),
        max_frames: Some(241), // 10 s in one pass, sound included
        role: Some(ModelRole::Video),
        uncensored: Some(true),
        only: Some(&[LTX25_FILES[0].1, LTX25_FILES[1].1, LTX25_FILES[2].1, LTX25_FILES[3].1, LTX25_FILES[4].1]),
        comfy_files: &LTX25_FILES,
        tier: Some(Tier::Fastest),
        note: "Video and its own synced sound in one pass, up to 10 s at 24 fps. Needs the licence accepted once \
               on Hugging Face and a token (HF_TOKEN or `hf auth login`).",
        ..D
    },
    Def {
        id: "ltx2-dev-fp8",
        name: "LTX-2.3 22B dev (fp8)",
        repo: "Lightricks/LTX-2.3-fp8",
        single_file_name: Some("ltx-2.3-22b-dev-fp8.safetensors"),
        deny_exact: Some(&["ltx-2.3-22b-distilled-fp8.safetensors"]),
        precision: Fp8,
        size_gb: 29.1,
        vram_gb: 29.0,
        streams: true,
        steps: 40,
        guidance: 3.0, // the authors' video CFG — see ltx2_adapter.py
        tier: BEST,
        note: "Joint audio and video in one pass, published in float8 — half the download of the same weights in \
               bfloat16. Needs the Gemma 3 prompt encoder, like every LTX-2.",
        ..LTX2_SHARED
    },
    Def {
        id: "ltx2-distilled-fp8",
        name: "LTX-2.3 22B distilled (fp8)",
        repo: "Lightricks/LTX-2.3-fp8",
        single_file_name: Some("ltx-2.3-22b-distilled-fp8.safetensors"),
        deny_exact: Some(&["ltx-2.3-22b-dev-fp8.safetensors"]),
        precision: Fp8,
        size_gb: 29.5,
        vram_gb: 29.0,
        streams: true,
        // The distilled schedule: eight steps at CFG 1 — the fast one, not a lower-quality one.
        steps: 8,
        guidance: 1.0,
        tier: Some(Tier::Fastest),
        note: "The 8-step distilled LTX-2.3, in float8. Same model, published schedule — fast because it needs \
               fewer steps, not because it renders smaller.",
        ..LTX2_SHARED
    },
    Def {
        id: "ltx2-dev-nvfp4",
        name: "LTX-2.3 22B dev (nvfp4)",
        repo: "Lightricks/LTX-2.3-nvfp4",
        single_file_name: Some("ltx-2.3-22b-dev-nvfp4.safetensors"),
        precision: Nvfp4,
        size_gb: 21.7,
        vram_gb: 22.0,
        streams: false,
        steps: 40,
        guidance: 3.0,
        tier: BEST,
        // Listed, not hidden: a real first-party model, four-bit by TRAINING (quantisation-aware
        // distillation) — the one way four bits holds up for diffusion. What it needs is kernels this
        // machine may lack: NVFP4 matmuls come from Triton codegen, which needs the Python headers.
        unsupported: Some(
            "NVFP4 needs Triton to compile its kernels, which needs the Python development headers \
             (python3-dev). Install them and this becomes selectable.",
        ),
        note: "Four-bit by quantisation-aware distillation, from the authors — the smallest LTX-2.3 there is.",
        ..LTX2_SHARED
    },
];

/// The talking stack. EchoMimicV3 is audio-driven: the waveform conditions the generation, so lips
/// follow the words. It needs a Wan 2.1 Fun base (VAE/text encoder) and a wav2vec encoder — three
/// downloads, one model. Chosen over Wan 2.2 S2V: 1.3B not 14B, 28 GB not 80 GB, and its dependencies
/// fit the environment this app already builds.
pub(crate) const TALK_MODEL: Def = Def {
    id: "echomimic-v3",
    kind: I2v,
    name: "EchoMimic V3 (lip-sync)",
    repo: "BadToBest/EchoMimicV3",
    pipeline: "WanFunInpaintAudioPipeline",
    params: "1.3B",
    license: "Apache-2.0",
    size_gb: 7.14,
    vram_gb: 10.0,
    audio_driven: Some(true),
    companions: Some(&["wan21-fun-1p3b", "wav2vec2-cn"]),
    max_pixels: 518_400, // 720x720
    size_multiple: 16,
    // The "flash" checkpoint, sampled with Flow-UniPC, at its own reference run's numbers: 8 steps, and a
    // second guidance for how hard the audio drives the mouth, apart from how hard the prompt drives the scene.
    steps: 8,
    guidance: 6.0,
    audio_guidance: Some(3.0),
    audio_scale: Some(1.0),
    sec_per_mp_step: 0.09,
    fps: Some(25),
    frame_multiple: Some(4),
    max_frames: Some(121),
    role: Some(ModelRole::Talk),
    uncensored: Some(true),
    keep: Some(&[]),
    note: "Lips follow the spoken line — the only model here that hears the audio. Human faces.",
    ..D
};

/// What an LTX-2 checkpoint cannot contain and cannot run without: the connectors, audio VAE, vocoder,
/// tokenizer and scheduler — identical across every merge of one LTX-2 revision. A companion, not a
/// choice. The REVISION matters: 2.3's VAE and connectors differ from 19B's, and parts of the wrong
/// revision load and render wrongly rather than fail.
const LTX2_SUPPORT: Def = Def {
    id: "ltx2-support",
    kind: I2v,
    name: "LTX-2.3 support files (connectors, vocoder, tokenizer)",
    // Not `Lightricks/LTX-2` (single files, no diffusers configs, configs of the 19B), nor
    // `Lightricks/LTX-2.5-Diffusers` (licence-gated; this app downloads without a token).
    repo: "diffusers/LTX-2.3-Diffusers",
    // Never instantiated on its own: the loader assembles the pipeline around the user's checkpoint.
    pipeline: "",
    params: "12B",
    license: "LTX Open Weights",
    // Measured against the live repo with the deny list applied.
    size_gb: 8.3,
    vram_gb: 7.0,
    max_pixels: 1_400_000,
    size_multiple: 32,
    steps: 20,
    guidance: 3.0,
    sec_per_mp_step: 0.35,
    // Deliberately NO role: reached by the Fix button on the checkpoint that needs it, not a row of its own.
    uncensored: Some(true),
    // Only the WEIGHTS of components the checkpoint carries are denied — every `config.json` stays (it
    // tells diffusers the shape the user's tensors take). The video VAE is NOT denied: diffusers'
    // single-file converter folds the checkpoint's flat ComfyUI VAE layout wrongly (texture lost).
    deny: &[
        "ltx-2-",                               // every official transformer variant: 170 GB
        "transformer/diffusion_pytorch_model",  // the user's checkpoint replaces it
        "text_encoder/diffusion_pytorch_model", // Gemma 3, 100 GB fp32: supplied as a Q8_0 GGUF
        "text_encoder/model-",
        "latent_upsampler/", // a separate upscaling stage this app does not run
    ],
    // The connectors ship TWICE (sharded and whole); exact, so the shards' `.index.json` survives.
    deny_exact: Some(&["connectors/diffusion_pytorch_model.safetensors"]),
    note: "The parts no LTX-2 checkpoint contains, except the prompt encoder — that is the Gemma 3 GGUF you supply.",
    ..D
};

const TALK_BASE: Def = Def {
    id: "wan21-fun-1p3b",
    kind: I2v,
    name: "Wan 2.1 Fun 1.3B (base for lip-sync)",
    repo: "alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP",
    pipeline: "WanFunInpaintAudioPipeline",
    params: "1.3B",
    license: "Apache-2.0",
    size_gb: 19.81,
    vram_gb: 8.0,
    max_pixels: 518_400,
    size_multiple: 16,
    steps: 20,
    guidance: 4.5,
    sec_per_mp_step: 0.09,
    fps: Some(25),
    frame_multiple: Some(4),
    max_frames: Some(121),
    // Its VAE, T5 and CLIP ship as .pth — without this the download takes the transformer alone.
    keep: Some(&[".pth"]),
    note: "VAE and text encoder EchoMimic V3 builds on — downloaded with it.",
    ..D
};

const TALK_AUDIO_ENCODER: Def = Def {
    id: "wav2vec2-cn",
    kind: Speech,
    name: "wav2vec 2.0 (audio encoder)",
    repo: "TencentGameMate/chinese-wav2vec2-base",
    pipeline: "Wav2Vec2Model",
    params: "95M",
    precision: Fp32,
    license: "MIT",
    size_gb: 0.39,
    vram_gb: 1.0,
    // The fairseq checkpoint is another serialisation of the same model; transformers loads the .bin.
    deny: &["chinese-wav2vec2-base-fairseq-ckpt.pt"],
    keep: Some(&[".bin"]),
    note: "Turns the spoken line into the features that drive the mouth.",
    ..D
};

/// The soundtrack model. MMAudio WATCHES the finished clip (CLIP features at 8 fps, Synchformer at
/// 25 fps), so a footstep lands on the frame the foot does; the prompt still steers it.
pub(crate) const AUDIO_MODEL: Def = Def {
    id: "mmaudio",
    kind: Audio,
    name: "MMAudio large 44k v2",
    repo: "hkchengrex/MMAudio",
    revision: "eb13a1a98fdbec91753775c57b074ccdfc60587c",
    pipeline: "MMAudio",
    params: "1.0B",
    precision: Fp32,
    license: "CC-BY-NC-4.0 (weights)",
    size_gb: 6.29,
    vram_gb: 6.0,
    // The authors' demo settings.
    steps: 25,
    guidance: 4.5,
    role: Some(ModelRole::Ambience),
    uncensored: Some(true),
    companions: Some(&["mmaudio-clip", "mmaudio-vocoder"]),
    // The shelf holds training checkpoints (36 GB) beside the one model.
    only: Some(&[
        "weights/mmaudio_large_44k_v2.pth",
        "ext_weights/v1-44.pth",
        "ext_weights/synchformer_state_dict.pth",
    ]),
    keep: Some(&[".pth"]),
    note: "Watches the clip and scores it — sound in sync with what is on screen, steered by the soundtrack \
           prompt. 44.1 kHz.",
    ..D
};

/// The image encoder MMAudio reads the clip's frames with (DFN5B CLIP).
const MMAUDIO_CLIP: Def = Def {
    id: "mmaudio-clip",
    name: "DFN5B CLIP ViT-H/14 (MMAudio's frame reader)",
    repo: "apple/DFN5B-CLIP-ViT-H-14-378",
    revision: "01b771ed0d1395ca5ffdd279897d665ebe00dfd2",
    pipeline: "",
    params: "986M",
    license: "Apple ML Research (research use)",
    size_gb: 3.95,
    vram_gb: 2.0,
    role: None,
    companions: None,
    only: Some(&["open_clip_config.json", "open_clip_pytorch_model.bin"]),
    keep: Some(&[".bin"]),
    note: "Lets MMAudio see what happens in the clip.",
    ..AUDIO_MODEL
};

/// The vocoder MMAudio's 44.1 kHz mode turns spectrograms into sound with.
const MMAUDIO_VOCODER: Def = Def {
    id: "mmaudio-vocoder",
    name: "BigVGAN v2 44 kHz (MMAudio's vocoder)",
    repo: "nvidia/bigvgan_v2_44khz_128band_512x",
    revision: "95a9d1dcb12906c03edd938d77b9333d6ded7dfb",
    pipeline: "",
    params: "122M",
    precision: Fp32,
    license: "MIT",
    size_gb: 0.49,
    vram_gb: 1.0,
    role: None,
    companions: None,
    only: Some(&["config.json", "bigvgan_generator.pt"]),
    keep: Some(&[".pt"]),
    note: "Turns MMAudio's spectrogram into a waveform.",
    ..AUDIO_MODEL
};

/// What every voice shares.
const VOICE: Def = Def { kind: Speech, precision: Fp32, role: Some(ModelRole::Voice), uncensored: Some(true), ..D };

/// Speech: no single engine covers every need. Kokoro — 9 languages, tiny, fastest, no Czech. XTTS v2 —
/// 17 languages INCLUDING Czech, voice cloning, non-commercial. MMS — one small model per language, no
/// Czech (Meta never released `ces`, checked against all 1141 repos).
pub(crate) const KOKORO_MODEL: Def = Def {
    id: "kokoro-82m",
    name: "Kokoro 82M",
    repo: "hexgrad/Kokoro-82M",
    pipeline: "KPipeline",
    params: "82M",
    license: "Apache-2.0",
    size_gb: 0.35,
    vram_gb: 1.0,
    deny: &["samples/", "eval/", "DONATE.md", "EVAL.md", "SAMPLES.md", "VOICES.md"],
    keep: Some(&[".pth", ".pt"]),
    note: "Fastest and smallest. English, Spanish, French, Italian, Hindi, Japanese, Portuguese, Chinese — no Czech.",
    ..VOICE
};

const XTTS_MODEL: Def = Def {
    id: "xtts-v2",
    name: "XTTS v2",
    repo: "coqui/XTTS-v2",
    pipeline: "Xtts",
    params: "467M",
    license: "CPML (non-commercial)",
    size_gb: 1.87,
    vram_gb: 3.0,
    deny: &["samples/"],
    keep: Some(&[".pth", ".pt"]),
    note: "The only engine here that speaks Czech. 17 languages, 58 voices. Non-commercial use only.",
    ..VOICE
};

/// Chatterbox Multilingual V3 (Resemble AI): 23 languages, the most natural delivery of any open TTS
/// here, MIT. No Czech — XTTS keeps that.
const CHATTERBOX_MODEL: Def = Def {
    id: "chatterbox-mtl",
    name: "Chatterbox Multilingual V3",
    repo: "ResembleAI/chatterbox",
    revision: "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18",
    pipeline: "Chatterbox",
    params: "0.5B",
    license: "MIT",
    size_gb: 3.21,
    vram_gb: 5.0,
    guidance: 0.5,
    // The multilingual V3 set; the repo also carries the English-only and older multilingual weights.
    only: Some(&[
        "t3_mtl23ls_v3.safetensors",
        "s3gen.pt",
        "ve.pt",
        "conds.pt",
        "grapheme_mtl_merged_expanded_v1.json",
        "Cangjie5_TC.json",
    ]),
    keep: Some(&[".pt"]),
    note: "The most natural open voice: 23 languages, expressive delivery. Each clip carries Resemble's \
           inaudible Perth watermark.",
    ..VOICE
};

/// One MMS model; `id`, `name`, `repo` and `note` are filled per language.
const MMS_MODEL: Def = Def {
    pipeline: "VitsModel",
    params: "36M",
    license: "CC-BY-NC-4.0",
    size_gb: 0.15,
    vram_gb: 1.0,
    keep: Some(&[]),
    ..VOICE
};

/// ISO 639-3 code → display name, verified to exist as `facebook/mms-tts-<code>`.
pub const MMS_LANGUAGES: &[(&str, &str)] = &[
    ("deu", "German"),
    ("pol", "Polish"),
    ("ukr", "Ukrainian"),
    ("rus", "Russian"),
    ("spa", "Spanish"),
    ("fra", "French"),
    ("por", "Portuguese"),
    ("nld", "Dutch"),
    ("tur", "Turkish"),
    ("hun", "Hungarian"),
    ("ron", "Romanian"),
    ("ell", "Greek"),
    ("swe", "Swedish"),
    ("fin", "Finnish"),
    ("bul", "Bulgarian"),
    ("lav", "Latvian"),
    ("ara", "Arabic"),
    ("hin", "Hindi"),
    ("ind", "Indonesian"),
    ("vie", "Vietnamese"),
    ("tha", "Thai"),
    ("kor", "Korean"),
    ("heb", "Hebrew"),
    ("fas", "Persian"),
    ("ben", "Bengali"),
    ("tam", "Tamil"),
    ("swh", "Swahili"),
];

/// Krea 2's prompt reader (Qwen3-VL 4B) and VAE, as ComfyUI packages them: every Krea 2 fine-tune ships
/// the denoiser alone and borrows these.
const KREA2_SUPPORT: Def = Def {
    id: "krea2-support",
    name: "Krea 2 support files (text encoder, VAE)",
    repo: "Comfy-Org/Krea-2",
    revision: "eb1eddd3983a54678545a9b2c178c5853b30f7be",
    backend: COMFY,
    // Never rendered on its own — no role, reached through its parent.
    pipeline: "",
    params: "4B",
    license: "Krea 2 Community License",
    size_gb: 9.1,
    vram_gb: 9.0,
    max_pixels: 2_100_000,
    size_multiple: 16,
    steps: 10,
    guidance: 1.0,
    sec_per_mp_step: 0.6,
    uncensored: Some(true),
    only: Some(&["text_encoders/qwen3vl_4b_bf16.safetensors", "vae/qwen_image_vae.safetensors"]),
    note: "Krea 2 text encoder and VAE, shared by every Krea 2 model.",
    ..D
};

/// What the support bundles below share: never rendered on their own.
const COMFY_SUPPORT: Def = Def {
    kind: I2v,
    backend: COMFY,
    pipeline: "",
    max_pixels: 921_600,
    size_multiple: 16,
    steps: 4,
    guidance: 1.0,
    sec_per_mp_step: 0.6,
    uncensored: Some(true),
    ..D
};

/// Wan 2.2's prompt reader (UMT5-XXL, float8) and VAE.
const WAN22_SUPPORT: Def = Def {
    id: "wan22-support",
    name: "Wan 2.2 support files (text encoder, VAE)",
    repo: "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
    revision: "ee6f4a40737a995bf5818954cfce6d59443b0f04",
    params: "5.7B",
    precision: Fp8,
    license: "Apache-2.0",
    size_gb: 7.0,
    vram_gb: 7.0,
    only: Some(&[
        "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "split_files/vae/wan_2.1_vae.safetensors",
    ]),
    note: "Wan 2.2 text encoder and VAE, shared by every Wan 2.2 14B model.",
    ..COMFY_SUPPORT
};

/// lightx2v's step-distill LoRAs for Wan 2.2 I2V (the 1022 release): 4 steps at CFG 1 instead of 40 at
/// 3.5 — one for each expert.
const WAN22_LIGHTNING: Def = Def {
    id: "wan22-lightning",
    name: "Wan 2.2 4-step distill LoRAs (lightx2v)",
    repo: "lightx2v/Wan2.2-Distill-Loras",
    revision: "570044187a5219776ef30a5c60c6f76428a3a10a",
    params: "rank 64",
    license: "Apache-2.0",
    size_gb: 1.37,
    vram_gb: 1.0,
    only: Some(&[
        "wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors",
        "wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors",
    ]),
    note: "Cuts Wan 2.2 from 40 steps to 4.",
    ..COMFY_SUPPORT
};

/// HunyuanVideo 1.5's prompt readers, VAE and image encoder.
const HUNYUAN15_SUPPORT: Def = Def {
    id: "hunyuan15-support",
    name: "HunyuanVideo 1.5 support files (text encoders, VAE, image encoder)",
    repo: "Comfy-Org/HunyuanVideo_1.5_repackaged",
    revision: "1405a2b738c29b890cf6d03fc038d8d3e92eeed7",
    params: "7B",
    precision: Fp8,
    license: "Tencent Hunyuan Community License",
    size_gb: 13.2,
    vram_gb: 10.0,
    only: Some(&[
        "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
        "split_files/text_encoders/byt5_small_glyphxl_fp16.safetensors",
        "split_files/vae/hunyuanvideo15_vae_fp16.safetensors",
        "split_files/clip_vision/sigclip_vision_patch14_384.safetensors",
    ]),
    note: "Shared by both HunyuanVideo 1.5 models.",
    ..COMFY_SUPPORT
};

/// SeedVR2 7B (ByteDance): one-step diffusion restoration — upscales a picture or a whole clip, frames
/// kept consistent. float8 halves the 16.5 GB weights so it sits on one card beside the tiled VAE.
const SEEDVR2: Def = Def {
    id: "seedvr2-7b",
    kind: I2v,
    name: "SeedVR2 7B",
    repo: "Comfy-Org/SeedVR2",
    revision: "df48879708206a403d2a61acd55578c2e80fd233",
    backend: COMFY,
    pipeline: "seedvr2",
    params: "7B",
    precision: Fp8,
    license: "Apache-2.0",
    size_gb: 8.74,
    vram_gb: 14.0,
    max_pixels: 8_294_400, // 4K: the output, not the input
    size_multiple: 16,
    steps: 1,
    guidance: 1.0,
    sec_per_mp_step: 1.5,
    role: Some(ModelRole::Upscale),
    uncensored: Some(true),
    only: Some(&["diffusion_models/seedvr2_7b_fp8_e4m3fn.safetensors", "vae/seedvr2_ema_vae_fp16.safetensors"]),
    comfy_files: &[
        ("unet", "diffusion_models/seedvr2_7b_fp8_e4m3fn.safetensors"),
        ("vae", "vae/seedvr2_ema_vae_fp16.safetensors"),
    ],
    tier: BEST,
    note: "Upscales images and video ×1–4 in one diffusion step, frames kept consistent. Runs through ComfyUI.",
    ..D
};

/// RIFE 4.26 (Practical-RIFE): new frames between the ones a clip has — 2× is 30 → 60 fps. Small, fast.
const RIFE: Def = Def {
    id: "rife-426",
    kind: I2v,
    name: "RIFE 4.26",
    repo: "Comfy-Org/Frame-Interpolation",
    revision: "219da3c9d8c357ceaf457fc1d5932c6e861b8dee",
    backend: COMFY,
    pipeline: "rife",
    params: "6M",
    precision: Fp32,
    license: "MIT",
    size_gb: 0.023,
    vram_gb: 3.0,
    max_pixels: 8_294_400,
    size_multiple: 1,
    steps: 1,
    guidance: 1.0,
    sec_per_mp_step: 0.01,
    role: Some(ModelRole::Interpolate),
    uncensored: Some(true),
    only: Some(&["frame_interpolation/rife_v4.26.safetensors"]),
    comfy_files: &[("interp", "frame_interpolation/rife_v4.26.safetensors")],
    tier: BEST,
    note: "Smoother motion: 2–8× the frames of a clip. Runs through ComfyUI.",
    ..D
};

/// TRELLIS.2 4B (Microsoft): a picture of one thing into a textured 3D model — its shape, then its
/// colours — which ComfyUI's mesh nodes close, thin out, unwrap and paint.
const TRELLIS2: Def = Def {
    id: "trellis-2",
    kind: I2v,
    name: "TRELLIS.2 4B",
    repo: "Comfy-Org/TRELLIS.2",
    revision: "430a9d09b2416687018c8fe8edced2ad4858a439",
    backend: COMFY,
    pipeline: "trellis2",
    params: "4B",
    precision: Bf16,
    license: "MIT; its image reader: DINOv3 License",
    size_gb: 13.595,
    vram_gb: 16.0,
    max_pixels: 1_048_576, // the picture is read at 1024×1024
    size_multiple: 16,
    steps: 56, // 12 rough shape, 20 + 12 fine shape, 12 colour
    guidance: 7.5,
    sec_per_mp_step: 2.0,
    companions: Some(&["birefnet"]),
    role: Some(ModelRole::Mesh),
    uncensored: Some(true),
    only: Some(&[
        "diffusion_models/trellis_2_bf16.safetensors",
        "vae/trellis_2_shape_vae_bf16.safetensors",
        "vae/trellis_2_texture_vae_bf16.safetensors",
        "clip_vision/dino_v3_vit_l.safetensors",
    ]),
    comfy_files: &[
        ("unet", "diffusion_models/trellis_2_bf16.safetensors"),
        ("vae", "vae/trellis_2_shape_vae_bf16.safetensors"),
        ("color_vae", "vae/trellis_2_texture_vae_bf16.safetensors"),
        ("clip_vision", "clip_vision/dino_v3_vit_l.safetensors"),
        ("cutout", "birefnet:background_removal/birefnet.safetensors"),
    ],
    tier: BEST,
    note: "A picture of one thing → a textured 3D model (GLB). Runs through ComfyUI.",
    ..D
};

/// BiRefNet: cuts the thing out of its picture before TRELLIS.2 reads it.
const BIREFNET: Def = Def {
    id: "birefnet",
    name: "BiRefNet (background removal)",
    repo: "Comfy-Org/BiRefNet",
    revision: "884af709e9b795d89dafbf97f29c8d6a2386f5c6",
    params: "221M",
    license: "MIT",
    size_gb: 0.444,
    vram_gb: 2.0,
    only: Some(&["background_removal/birefnet.safetensors"]),
    note: "Cuts the subject out of a picture for TRELLIS.2.",
    ..COMFY_SUPPORT
};

/// Sizes stay integral — a float byte count leaks into state and reads wrong.
fn gb(n: f64) -> u64 {
    (n * 1e9).round() as u64
}

fn strings(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|x| x.to_string()).collect()
}

fn build(d: &Def) -> CatalogEntry {
    CatalogEntry {
        spec: ModelSpec {
            id: d.id.into(),
            kind: d.kind,
            name: d.name.into(),
            repo: d.repo.into(),
            revision: d.revision.into(),
            pipeline: d.pipeline.into(),
            single_file: None,
            config_repo: d.config_repo.map(Into::into),
            backend: d.backend,
            params: d.params.into(),
            precision: d.precision,
            single_file_name: d.single_file_name.map(Into::into),
            license: d.license.into(),
            size_bytes: gb(d.size_gb),
            vram_gb: d.vram_gb,
            streams: d.streams,
            multi_gpu: d.multi_gpu,
            audio_driven: d.audio_driven,
            audio_guidance: d.audio_guidance,
            audio_scale: d.audio_scale,
            companions: d.companions.map(strings),
            role: d.role,
            uncensored: d.uncensored,
            max_pixels: d.max_pixels,
            min_pixels: d.min_pixels,
            size_multiple: d.size_multiple,
            steps: d.steps,
            guidance: d.guidance,
            sec_per_mp_step: d.sec_per_mp_step,
            fps: d.fps,
            frame_multiple: d.frame_multiple,
            max_frames: d.max_frames,
            note: d.note.into(),
        },
        deny: strings(d.deny),
        deny_exact: d.deny_exact.map(strings),
        only: d.only.map(strings),
        unsupported: d.unsupported.map(Into::into),
        keep: d.keep.map(strings),
        base_family: None,
        tier: d.tier,
        comfy_files: (!d.comfy_files.is_empty())
            .then(|| d.comfy_files.iter().map(|&(k, v)| (k.into(), v.into())).collect()),
    }
}

fn mms_model(code: &str, label: &str) -> CatalogEntry {
    let mut e = build(&MMS_MODEL);
    e.spec.id = format!("mms-{code}");
    e.spec.name = format!("MMS {label}");
    e.spec.repo = format!("facebook/mms-tts-{code}");
    e.spec.note = format!("{label} only — one small model per language. Non-commercial.");
    e
}

/// Every model: images, video, the talking stack, support packs, tools, soundtrack, then speech.
pub static ALL_MODELS: LazyLock<Vec<CatalogEntry>> = LazyLock::new(|| {
    let rest = [
        TALK_MODEL,
        TALK_BASE,
        TALK_AUDIO_ENCODER,
        LTX2_SUPPORT,
        KREA2_SUPPORT,
        WAN22_SUPPORT,
        WAN22_LIGHTNING,
        HUNYUAN15_SUPPORT,
        SEEDVR2,
        RIFE,
        TRELLIS2,
        BIREFNET,
        AUDIO_MODEL,
        MMAUDIO_CLIP,
        MMAUDIO_VOCODER,
        CHATTERBOX_MODEL,
        KOKORO_MODEL,
        XTTS_MODEL,
    ];
    let defs = T2I.iter().chain(I2V).chain(&rest).map(build);
    defs.chain(MMS_LANGUAGES.iter().map(|&(code, label)| mms_model(code, label))).collect()
});

/// The image models, best known first.
pub static T2I_MODELS: LazyLock<&[CatalogEntry]> = LazyLock::new(|| &ALL_MODELS[..T2I.len()]);
/// The image-to-video models.
pub static I2V_MODELS: LazyLock<&[CatalogEntry]> = LazyLock::new(|| &ALL_MODELS[T2I.len()..T2I.len() + I2V.len()]);

/// A speakable choice: which engine, which language, which voice. The UI reads this list directly, so
/// it is the one place that knows what can be said.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Voice {
    pub id: String,
    pub model: String,
    pub label: String,
    pub language: String,
    /// Engine-specific handle: a Kokoro voice file, or an XTTS speaker name.
    pub handle: String,
    /// Language code the engine expects (Kokoro: "a"; XTTS: "cs").
    pub code: String,
}

/// Kokoro's voices: handle, label, language, code.
const KOKORO_VOICES_DEF: &[(&str, &str, &str, &str)] = &[
    ("af_heart", "Heart · female", "English (US)", "a"),
    ("af_bella", "Bella · female", "English (US)", "a"),
    ("af_nicole", "Nicole · female, soft", "English (US)", "a"),
    ("am_michael", "Michael · male", "English (US)", "a"),
    ("am_fenrir", "Fenrir · male, deep", "English (US)", "a"),
    ("bf_emma", "Emma · female", "English (UK)", "b"),
    ("bm_george", "George · male", "English (UK)", "b"),
    ("ef_dora", "Dora · female", "Spanish", "e"),
    ("ff_siwis", "Siwis · female", "French", "f"),
    ("if_sara", "Sara · female", "Italian", "i"),
    ("jf_alpha", "Alpha · female", "Japanese", "j"),
    ("pf_dora", "Dora · female", "Portuguese", "p"),
    ("zf_xiaobei", "Xiaobei · female", "Chinese", "z"),
    ("hf_alpha", "Alpha · female", "Hindi", "h"),
];

/// XTTS speaks these — Czech among them, which nothing else here does.
const XTTS_LANGUAGES: &[(&str, &str)] = &[
    ("cs", "Czech"),
    ("en", "English (US)"),
    ("de", "German"),
    ("pl", "Polish"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("nl", "Dutch"),
    ("tr", "Turkish"),
    ("ru", "Russian"),
    ("ar", "Arabic"),
    ("hu", "Hungarian"),
    ("ko", "Korean"),
    ("ja", "Japanese"),
    ("hi", "Hindi"),
    ("zh-cn", "Chinese"),
];

/// Five of XTTS's 58 built-in speakers — enough choice without a wall of names.
const XTTS_SPEAKERS: &[&str] =
    &["Ana Florence", "Claribel Dervla", "Damien Black", "Gitta Nikolina", "Viktor Menelaos"];

/// Chatterbox's languages, labelled like the other engines' so they group.
const CHATTERBOX_LANGUAGES: &[(&str, &str)] = &[
    ("en", "English (US)"),
    ("ar", "Arabic"),
    ("da", "Danish"),
    ("de", "German"),
    ("el", "Greek"),
    ("es", "Spanish"),
    ("fi", "Finnish"),
    ("fr", "French"),
    ("he", "Hebrew"),
    ("hi", "Hindi"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("ms", "Malay"),
    ("nl", "Dutch"),
    ("no", "Norwegian"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("ru", "Russian"),
    ("sv", "Swedish"),
    ("sw", "Swahili"),
    ("tr", "Turkish"),
    ("zh", "Chinese"),
];

fn voice(id: String, model: &str, label: &str, language: &str, handle: &str, code: &str) -> Voice {
    let s = |x: &str| x.to_string();
    Voice { id, model: s(model), label: s(label), language: s(language), handle: s(handle), code: s(code) }
}

/// Every voice: Chatterbox, Kokoro, XTTS, then MMS.
pub static VOICES: LazyLock<Vec<Voice>> = LazyLock::new(|| {
    let chatterbox = CHATTERBOX_LANGUAGES.iter().map(|&(code, language)| {
        voice(format!("chatterbox:{code}"), CHATTERBOX_MODEL.id, "Chatterbox · natural", language, "default", code)
    });
    let kokoro = KOKORO_VOICES_DEF.iter().map(|&(handle, label, language, code)| {
        voice(format!("kokoro:{handle}"), KOKORO_MODEL.id, label, language, handle, code)
    });
    let xtts = XTTS_LANGUAGES.iter().flat_map(|&(code, language)| {
        XTTS_SPEAKERS.iter().map(move |&sp| voice(format!("xtts:{code}:{sp}"), XTTS_MODEL.id, sp, language, sp, code))
    });
    let mms = MMS_LANGUAGES.iter().map(|&(code, language)| {
        voice(format!("mms:{code}"), &format!("mms-{code}"), "MMS · single voice", language, code, code)
    });
    chatterbox.chain(kokoro).chain(xtts).chain(mms).collect()
});

/// Kokoro's voices (a slice of [`VOICES`]).
pub static KOKORO_VOICES: LazyLock<&[Voice]> =
    LazyLock::new(|| &VOICES[CHATTERBOX_LANGUAGES.len()..][..KOKORO_VOICES_DEF.len()]);

/// The LTX-2 family: diffusers' LTX-2.3 and ComfyUI's LTX-2.5 workflow.
const SOUND_PIPELINES: &[&str] = &["LTX2ImageToVideoPipeline", "ltx25"];

/// True when the video model brings its own soundtrack out of the same pass (LTX-2 denoises picture and
/// sound together): the soundtrack PROMPT is dead text on these. Tested by the pipeline class — the fact
/// the engine branches on, so the two cannot drift.
pub fn makes_own_sound(m: &ModelSpec) -> bool {
    SOUND_PIPELINES.contains(&m.pipeline.as_str())
}

/// LTX-2 renders a clip in ONE pass, whatever its length: its soundtrack cannot be cut at a seam, so the
/// frame plan must not count seams (and passes of steps) that never happen.
pub fn renders_whole(m: &ModelSpec) -> bool {
    makes_own_sound(m)
}

pub const DEFAULT_T2I: &str = "z-image-turbo";

/// Never fails — an unknown id falls back to [`DEFAULT_T2I`].
pub fn model_by_id(id: &str) -> &'static CatalogEntry {
    let find = |id: &str| ALL_MODELS.iter().find(|m| m.spec.id == id);
    find(id).or_else(|| find(DEFAULT_T2I)).expect("the default model is in the catalog")
}

/// One file a ComfyUI workflow is built from, and the model that downloads it.
#[derive(Clone, Debug, PartialEq)]
pub struct ComfyPart<'a> {
    pub model: &'a CatalogEntry,
    pub file: String,
}

/// Which downloaded file plays which part in a ComfyUI model: the denoiser is the model's own file, the
/// text encoder and VAE a companion's. `Err` when it is not a ComfyUI model, or names a file no owner
/// downloads.
pub fn comfy_parts(model: &CatalogEntry) -> Result<BTreeMap<String, ComfyPart<'_>>, String> {
    let files = match &model.comfy_files {
        Some(f) if model.spec.backend == Some(Backend::Comfy) && !f.is_empty() => f,
        _ => return Err(format!("{} is not a ComfyUI model", model.spec.id)),
    };
    let companions = model.spec.companions.iter().flatten().map(|id| model_by_id(id));
    let owners: Vec<&CatalogEntry> = std::iter::once(model).chain(companions).collect();
    files
        .iter()
        .map(|(role, r)| {
            let (id, file) = r.split_once(':').unwrap_or((model.spec.id.as_str(), r.as_str()));
            match owners.iter().find(|m| m.spec.id == id) {
                Some(&owner) if wants_file_of(owner, file) => {
                    Ok((role.clone(), ComfyPart { model: owner, file: file.into() }))
                }
                _ => Err(format!("{}: {role} ({r}) is not a file it downloads", model.spec.id)),
            }
        })
        .collect()
}

/// The file filter of one catalogue entry.
pub fn wants_file_of(m: &CatalogEntry, path: &str) -> bool {
    fn or_none(x: &Option<Vec<String>>) -> &[String] {
        x.as_deref().unwrap_or_default()
    }
    wants_file(path, &m.deny, or_none(&m.keep), or_none(&m.deny_exact), or_none(&m.only))
}

/// Whether `path` is downloaded: `only` when set; else everything but `deny_exact`, dotfiles, notebook
/// checkpoints, duplicate formats (unless `keep`) and `deny` prefixes.
pub fn wants_file(path: &str, deny: &[String], keep: &[String], deny_exact: &[String], only: &[String]) -> bool {
    if !only.is_empty() {
        return only.iter().any(|x| x == path);
    }
    // Exact first: this is the list for paths a prefix would over-match.
    if deny_exact.iter().any(|x| x == path) || path.contains("/.ipynb_checkpoints/") || path.starts_with('.') {
        return false;
    }
    if !keep.iter().any(|e| path.ends_with(e.as_str())) && SKIP_EXT.iter().any(|e| path.ends_with(e)) {
        return false;
    }
    !deny.iter().any(|d| path.starts_with(d.as_str()))
}

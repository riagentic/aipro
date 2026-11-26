//! Single-file checkpoints, identified from their own tensor names. Pure.
//!
//! A checkpoint and a LoRA are the same container (safetensors) and differ only in what is inside: a
//! checkpoint carries every weight of every module, a LoRA low-rank deltas for a few. So the header's
//! names say the architecture; nothing here guesses from the filename, which a downloaded checkpoint
//! never tells the truth about.
//!
//! "Supported" means diffusers can build a whole pipeline from ONE file. A family outside that set is
//! still listed and named — with the reason it cannot load — rather than accepted and failed at render.

use aipro_contract::CheckpointFamily::{self, Flux, Ltx, Ltx2, Sd3, Sd15, Sd21, Sdxl, Unknown};
use aipro_contract::{ModelKind, ModelRole, ModelSpec, Precision};

use crate::lora::strip_safetensors;
use crate::media_catalog::CatalogEntry;

#[derive(Clone, Debug, PartialEq)]
pub struct CheckpointInfo {
    pub family: CheckpointFamily,
    /// float8 weights with their scales alongside — the ComfyUI packaging. Decides whether diffusers can
    /// read it at all (only LTX-2's loader can), and what the row says the file is stored as.
    pub fp8: bool,
    /// The diffusers class that can build a pipeline from this one file.
    pub pipeline: &'static str,
    pub kind: ModelKind,
    pub label: &'static str,
    /// The reference repo the pipeline CONFIG comes from (scheduler, tokenizer, `model_index.json`): a
    /// few hundred KB fetched once, so a single-file load is not fully offline the first time.
    pub config_repo: &'static str,
    /// The file really contains every module. FLUX and SD3 checkpoints are usually the transformer
    /// alone: their encoders and VAE come from the reference repo — gigabytes, not kilobytes.
    pub self_contained: bool,
    /// "" when the family is loadable; otherwise why it is not.
    pub unsupported: &'static str,
}

/// pipeline, kind, label, config repo, self-contained.
fn family_of(f: CheckpointFamily) -> (&'static str, ModelKind, &'static str, &'static str, bool) {
    use ModelKind::{I2v, T2i};
    match f {
        Sd15 => (
            "StableDiffusionPipeline",
            T2i,
            "Stable Diffusion 1.5",
            "stable-diffusion-v1-5/stable-diffusion-v1-5",
            true,
        ),
        Sd21 => ("StableDiffusionPipeline", T2i, "Stable Diffusion 2.1", "stabilityai/stable-diffusion-2-1", true),
        Sdxl => ("StableDiffusionXLPipeline", T2i, "SDXL", "stabilityai/stable-diffusion-xl-base-1.0", true),
        Sd3 => (
            "StableDiffusion3Pipeline",
            T2i,
            "Stable Diffusion 3",
            "stabilityai/stable-diffusion-3-medium-diffusers",
            false,
        ),
        Flux => ("FluxPipeline", T2i, "FLUX", "black-forest-labs/FLUX.1-dev", false),
        Ltx => ("LTXImageToVideoPipeline", I2v, "LTX-Video", "Lightricks/LTX-Video", false),
        Ltx2 => ("LTX2ImageToVideoPipeline", I2v, "LTX-2", "Lightricks/LTX-2", false),
        Unknown => ("", T2i, "unrecognised checkpoint", "", false),
    }
}

/// Per-family generation settings: the architecture's published defaults (a checkpoint is a retrain of
/// one), not a global guess. max pixels, size multiple, steps, guidance, s/MP/step, VRAM GB.
fn tuning(f: CheckpointFamily) -> (u64, u64, u64, f64, f64, f64) {
    match f {
        Sd15 | Unknown => (590_000, 8, 28, 7.5, 0.18, 4.0),
        Sd21 => (786_000, 8, 28, 7.5, 0.2, 6.0),
        Sdxl => (1_100_000, 8, 30, 6.0, 0.26, 10.0),
        Sd3 => (1_100_000, 16, 28, 5.0, 0.3, 14.0),
        Flux => (1_400_000, 16, 28, 3.5, 0.42, 18.0),
        Ltx => (1_400_000, 32, 8, 3.0, 0.05, 21.0),
        // Forty steps: twenty does not fail, it under-resolves (detail never finishes arriving). CFG 3 is
        // the authors' video guidance. A 19-22B transformer plus a ~49 GB text encoder: two cards at best.
        Ltx2 => (1_400_000, 32, 40, 3.0, 0.35, 48.0),
    }
}

/// Which architecture a checkpoint's tensor names belong to. Order matters: SDXL and SD 1.5 share the
/// UNet key space and differ by the second text encoder, so the discriminator is tested first.
pub fn fingerprint_checkpoint<S: AsRef<str>>(keys: &[S]) -> CheckpointInfo {
    let has = |needle: &str| keys.iter().any(|k| k.as_ref().contains(needle));
    let family = if has("double_blocks.0.img_attn") {
        Flux
    } else if has("joint_blocks.0.") {
        Sd3
    // LTX-2 BEFORE LTX: it kept `scale_shift_table` and `transformer_blocks`, so the 0.9.x rule matches it
    // too. Only LTX-2 has an audio half — diffusers' own markers (CHECKPOINT_KEY_NAMES["ltx2"]).
    } else if has("av_ca_a2v_gate_adaln_single") || has("audio_vae.per_channel_statistics") {
        Ltx2
    } else if has("scale_shift_table") && has("transformer_blocks.0.attn1") {
        Ltx
    } else if has("conditioner.embedders.1.model") {
        Sdxl
    } else if has("model.diffusion_model.input_blocks") {
        // 2.x swapped CLIP for OpenCLIP; the UNet is otherwise the same shape.
        if has("cond_stage_model.model.transformer") { Sd21 } else { Sd15 }
    } else {
        Unknown
    };
    // ComfyUI's scaled-float8 packaging: float8_e4m3 weights, each with a sibling `.weight_scale`, plus a
    // marker per layer. Handed that, diffusers reads the float8 bytes as the weights and renders noise.
    // LTX-2's loader unpacks it (every LTX-2 checkpoint ships so); for the rest it is refused up front.
    let fp8 = has(".weight_scale") || has(".comfy_quant");
    let (pipeline, kind, label, config_repo, self_contained) = family_of(family);
    let unsupported = match family {
        Unknown => "the tensor names match no architecture aipro can build a pipeline for",
        Ltx2 => "",
        _ if fp8 => {
            "packaged for ComfyUI — its weights are float8 with separate scale tensors, which diffusers cannot read"
        }
        _ => "",
    };
    CheckpointInfo { family, fp8, pipeline, kind, label, config_repo, self_contained, unsupported }
}

/// `ckpt:` marks an id as a file on disk rather than a catalogue entry.
pub const CHECKPOINT_PREFIX: &str = "ckpt:";

pub fn is_checkpoint_id(id: &str) -> bool {
    id.starts_with(CHECKPOINT_PREFIX)
}

pub fn checkpoint_id(file: &str) -> String {
    format!("{CHECKPOINT_PREFIX}{file}")
}

/// A checkpoint, described exactly like a catalogue model, so geometry, ETA and the engine request read
/// it without knowing where it came from. `repo`/`revision` are empty: the weights are the file on disk.
pub fn checkpoint_spec(file: &str, path: &str, size_bytes: u64, info: &CheckpointInfo) -> CatalogEntry {
    let (max_pixels, size_multiple, steps, guidance, sec_per_mp_step, vram_gb) = tuning(info.family);
    let video = info.kind == ModelKind::I2v;
    // LTX-2 renders the clip in ONE pass with its soundtrack: its frame cap is the clip, not a segment.
    let (fps, max_frames) = if info.family == Ltx2 { (25, 241) } else { (24, 121) };
    let note = if !info.unsupported.is_empty() {
        format!("{} — {}", info.label, info.unsupported)
    } else if info.family == Ltx2 {
        // Two needs, two remedies: Fix downloads the support files; the Gemma 3 encoder only the user can supply.
        format!(
            "{} · video with its own sound. Needs the LTX-2 support files (fetched with it) and a Gemma 3 12B GGUF \
             prompt encoder (aipro finds one among its models).",
            info.label
        )
    } else if info.self_contained {
        format!("{} checkpoint, loaded from one file", info.label)
    } else {
        format!("{} checkpoint — its encoders and VAE come from {}", info.label, info.config_repo)
    };
    CatalogEntry {
        spec: ModelSpec {
            id: checkpoint_id(file),
            kind: info.kind,
            name: strip_safetensors(file).into(),
            repo: String::new(),
            revision: String::new(),
            pipeline: info.pipeline.into(),
            single_file: Some(path.into()),
            config_repo: Some(info.config_repo.into()),
            backend: None,
            params: info.label.into(),
            // What the file itself is stored as, read from its own tensors.
            precision: if info.fp8 { Precision::Fp8 } else { Precision::Bf16 },
            single_file_name: None,
            license: "as supplied".into(),
            size_bytes,
            vram_gb,
            // Derived: a 19-22B LTX-2 does not fit a 24 GB card and streams from RAM — said on the row
            // rather than as an out-of-memory error twenty minutes into a load.
            streams: vram_gb > 24.0,
            multi_gpu: vram_gb > 24.0,
            audio_driven: None,
            audio_guidance: None,
            audio_scale: None,
            // What no checkpoint can contain: LTX-2's prompt connectors, the same for every merge.
            companions: (info.family == Ltx2).then(|| vec!["ltx2-support".into()]),
            role: Some(if video { ModelRole::Video } else { ModelRole::Image }),
            // A local file carries no restriction this app can verify: shown under both switches.
            uncensored: Some(true),
            max_pixels,
            min_pixels: None,
            size_multiple,
            steps,
            guidance,
            sec_per_mp_step,
            fps: video.then_some(fps),
            frame_multiple: video.then_some(8),
            max_frames: video.then_some(max_frames),
            note,
        },
        deny: vec![],
        deny_exact: None,
        only: None,
        // Why it cannot run, when it cannot: the row greys out with the reason instead of failing late.
        unsupported: (!info.unsupported.is_empty()).then(|| info.unsupported.into()),
        keep: None,
        // So a LoRA can match by architecture: every SDXL retrain (Pony, Illustrious, NoobAI) takes an
        // SDXL adapter, and none says so in its filename.
        base_family: Some(info.family),
        tier: None,
        comfy_files: None,
    }
}

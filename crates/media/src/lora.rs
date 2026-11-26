//! LoRAs: what each file fits, read from its own tensor names (choosing, mixing and weighting them is the
//! app's). Pure.
//!
//! A LoRA is trained against one architecture's module names: a Wan adapter on LTX matches nothing. The
//! names sit in the safetensors header at the start of the file, so one ranged request answers it.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use aipro_contract::CheckpointFamily;
use aipro_contract::LoraRole;
use regex::Regex;

/// Architectures a LoRA can be hosted on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoraFamily {
    Wan,
    ZImage,
    QwenImage,
    QwenImage21,
    Ltx,
    Ltx2,
    Chroma,
    Sdxl,
    Sd15,
}

impl LoraFamily {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wan => "wan",
            Self::ZImage => "z-image",
            Self::QwenImage => "qwen-image",
            Self::QwenImage21 => "qwen-image-21",
            Self::Ltx => "ltx",
            Self::Ltx2 => "ltx2",
            Self::Chroma => "chroma",
            Self::Sdxl => "sdxl",
            Self::Sd15 => "sd15",
        }
    }

    /// The catalogue models it covers.
    pub const fn models(self) -> &'static [&'static str] {
        match self {
            Self::Wan => &["wan22-i2v-a14b"],
            Self::ZImage => &["z-image-turbo"],
            Self::QwenImage => &["qwen-image-2512"],
            // A different network, not a revision: 2512 adapters do not load on 2.1.
            Self::QwenImage21 => &["qwen-image-21"],
            Self::Chroma => &["chroma1-hd"],
            // In the catalogue only as the user's own checkpoints, matched by architecture (`bases`).
            Self::Ltx | Self::Ltx2 | Self::Sdxl | Self::Sd15 => &[],
        }
    }

    /// The supplied-checkpoint architectures it attaches to — what filenames cannot answer: Pony,
    /// Illustrious and NoobAI are all SDXL retrains, so one SDXL adapter loads onto each.
    pub const fn bases(self) -> &'static [CheckpointFamily] {
        match self {
            Self::Wan | Self::ZImage | Self::QwenImage | Self::QwenImage21 => &[],
            Self::Ltx => &[CheckpointFamily::Ltx],
            Self::Ltx2 => &[CheckpointFamily::Ltx2],
            Self::Chroma => &[CheckpointFamily::Flux],
            Self::Sdxl => &[CheckpointFamily::Sdxl],
            Self::Sd15 => &[CheckpointFamily::Sd15, CheckpointFamily::Sd21],
        }
    }

    /// An adapter patches one pipeline, which makes stills or frames — never both. Keeping them apart
    /// stops an SDXL style adapter being handed to a Wan render, where it would match nothing.
    pub const fn role(self) -> LoraRole {
        match self {
            Self::Wan | Self::Ltx | Self::Ltx2 => LoraRole::Video,
            _ => LoraRole::Image,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Wan => "Wan video",
            Self::ZImage => "Z-Image",
            Self::QwenImage => "Qwen-Image",
            Self::QwenImage21 => "Qwen-Image 2.1",
            Self::Ltx => "LTX-Video",
            Self::Ltx2 => "LTX-2",
            Self::Chroma => "Chroma / FLUX",
            Self::Sdxl => "SDXL / Pony",
            Self::Sd15 => "Stable Diffusion 1.5",
        }
    }
}

/// kohya/ComfyUI (`lora_down`/`lora_up`) or diffusers (`lora_A`/`lora_B`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoraFormat {
    Kohya,
    Diffusers,
    Unknown,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LoraInfo {
    pub family: Option<LoraFamily>,
    pub format: LoraFormat,
    pub tensors: u64,
    /// Catalogue model ids it can attach to.
    pub models: &'static [&'static str],
    /// What the trainer called it, from the file's own metadata; "" if none.
    pub title: String,
}

/// The human name a trainer wrote into the file: `modelspec.title` (Stability's model-spec field), else
/// kohya's `ss_output_name`. Neither is guaranteed nor authoritative — a label shown beside the filename
/// (what a prompt tag must match), not instead of it.
pub fn lora_title(metadata: &BTreeMap<String, String>) -> String {
    metadata.get("modelspec.title").or_else(|| metadata.get("ss_output_name")).map_or("", |s| s.trim()).into()
}

/// Identify a LoRA from its tensor names. Each signature was read from a real published adapter:
///
/// - wan: `diffusion_model.blocks.0.cross_attn.k.lora_down.weight`
/// - z-image: `diffusion_model.context_refiner.0.attention.to_k.lora_down.weight`
/// - qwen-image: `transformer_blocks.0.attn.add_k_proj.alpha`
/// - sdxl: `lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight`,
///   `lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_k...`
/// - sd15: `lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight`
pub fn fingerprint<S: AsRef<str>>(keys: &[S], metadata: &BTreeMap<String, String>) -> LoraInfo {
    use LoraFamily::*;
    let has = |needle: &str| keys.iter().any(|k| k.as_ref().contains(needle));
    let format = if has("lora_down") {
        LoraFormat::Kohya
    } else if has("lora_A") || has("lora_B") {
        LoraFormat::Diffusers
    } else {
        LoraFormat::Unknown
    };
    // SDXL and SD 1.5 share a UNet shape and differ by name; any one tell is decisive: a second text
    // encoder (SDXL's alone), the original UNet naming kohya emits for SDXL (`input_blocks`), or a second
    // transformer block per level (1.5 has one) — which matters for the many UNet-only adapters.
    let sdxl = has("lora_te2_")
        || has("text_encoder_2")
        || has("lora_unet_input_blocks")
        || has("lora_unet_middle_block")
        || has("lora_unet_output_blocks")
        || has("transformer_blocks_1_")
        || has("transformer_blocks.1.");
    // Order matters: Z-Image also has `diffusion_model.`, so its context_refiner goes before Wan's block
    // layout — and every transformer architecture before the UNet ones, told partly by a shared name's depth.
    let family = if has("context_refiner") {
        Some(ZImage)
    // Qwen-Image 2.1's SwiGLU gate is its alone, read before the depth heuristics: its
    // `transformer_blocks.1.` is SDXL's tell too.
    } else if has("img_mlp.gate_layer") {
        Some(QwenImage21)
    } else if has("cross_attn.k_img") || has("diffusion_model.blocks") {
        Some(Wan)
    } else if has("add_k_proj") || has("add_q_proj") {
        Some(QwenImage)
    } else if has("double_blocks") || has("single_blocks") {
        Some(Chroma)
    // LTX-2 MUST come before the SDXL depth heuristic: its adapters carry `transformer_blocks.1.`. The audio
    // blocks are its alone; the prefixed transformer_blocks catch video-only adapters (Wan uses
    // `diffusion_model.blocks`, Qwen has no `diffusion_model.` prefix).
    } else if has("audio_attn") || has("video_to_audio_attn") || has("diffusion_model.transformer_blocks") {
        Some(Ltx2)
    } else if has("transformer_blocks") && has("scale_shift_table") {
        Some(Ltx)
    } else if sdxl {
        Some(Sdxl)
    } else if has("lora_te_") || has("lora_unet_") || has("unet.down_blocks") {
        Some(Sd15)
    } else {
        None
    };
    LoraInfo {
        family,
        format,
        tensors: keys.len() as u64,
        models: family.map_or(&[], LoraFamily::models),
        title: lora_title(metadata),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoraSource {
    pub url: String,
    pub name: String,
}

const HF: &str = "https://huggingface.co";

static REPO_FILE: LazyLock<Regex> = LazyLock::new(|| {
    // JS `\w` is ASCII and `.` stops at any line terminator.
    Regex::new(r"^([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)(?::([^\n\r\x{2028}\x{2029}]+))?$").unwrap()
});

/// Accept what people paste: a full file URL, a `blob` page URL, or `owner/repo:path/to/file.safetensors`.
/// The direct download URL, or `None` when it is not something we can fetch.
pub fn parse_lora_source(input: &str) -> Option<LoraSource> {
    let raw = input.trim();
    if raw.is_empty() {
        return None;
    }
    let named = |url: String| Some(LoraSource { name: decode_uri_component(url.rsplit('/').next()?)?, url });
    let scheme = |s: &str| raw.get(..s.len()).is_some_and(|p| p.eq_ignore_ascii_case(s));
    if scheme("http://") || scheme("https://") {
        // A Hub page link points at `/blob/`; the bytes are at `/resolve/`.
        let direct = raw.replacen("/blob/", "/resolve/", 1);
        let direct = direct.split('?').next().unwrap_or_default();
        return if direct.ends_with(".safetensors") { named(direct.into()) } else { None };
    }
    let m = REPO_FILE.captures(raw)?;
    let file = m.get(3)?.as_str(); // a repo alone does not say which file
    let path: Vec<String> = file.split('/').map(encode_uri_component).collect();
    named(format!("{HF}/{}/{}/resolve/main/{}", &m[1], &m[2], path.join("/")))
}

/// JS `encodeURIComponent`.
fn encode_uri_component(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'!' | b'~' | b'*' | b'\'' | b'(' | b')' => {
                (b as char).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// JS `decodeURIComponent`; `None` where it would throw (a bad escape, or bytes that are not UTF-8).
fn decode_uri_component(s: &str) -> Option<String> {
    let (b, mut out, mut i) = (s.as_bytes(), vec![], 0);
    while i < b.len() {
        if b[i] == b'%' {
            let hex = b.get(i + 1..i + 3).filter(|h| h.iter().all(u8::is_ascii_hexdigit))?;
            out.push(u8::from_str_radix(std::str::from_utf8(hex).ok()?, 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// An adapter worth shipping by default — all SPEED adapters, verified to exist and fingerprinted from
/// their own headers (style is a matter of taste; a 10x step cut is useful to everyone). Wan 2.2 is a
/// two-expert MoE, so its distillation is two files: one per expert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BuiltinLora {
    pub id: &'static str,
    pub name: &'static str,
    pub family: LoraFamily,
    pub urls: &'static [&'static str],
    pub size_bytes: u64,
    /// Sampler steps to use while this adapter is on.
    pub steps: u64,
    pub note: &'static str,
}

pub const BUILTIN_LORAS: &[BuiltinLora] = &[
    BuiltinLora {
        id: "wan22-4step",
        name: "Wan 2.2 · 4-step distill",
        family: LoraFamily::Wan,
        urls: &[
            "https://huggingface.co/lightx2v/Wan2.2-Distill-Loras/resolve/main/wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors",
            "https://huggingface.co/lightx2v/Wan2.2-Distill-Loras/resolve/main/wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors",
        ],
        size_bytes: 1_370_000_000,
        steps: 4,
        note: "40 steps to 4 — turns the best video model from impractical into usable.",
    },
    BuiltinLora {
        id: "qwen-8step",
        name: "Qwen-Image 2512 · 8-step Lightning",
        family: LoraFamily::QwenImage,
        // The 2512 build — the original Qwen-Image-Lightning was trained on pre-2512 weights and drifts here.
        urls: &[
            "https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning/resolve/main/Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors",
        ],
        size_bytes: 850_000_000,
        steps: 8,
        note: "30 steps to 8 on the highest-fidelity image model.",
    },
];

/// `name` without a trailing `.safetensors` (any case).
pub(crate) fn strip_safetensors(name: &str) -> &str {
    const EXT: &str = ".safetensors";
    match name.len().checked_sub(EXT.len()).and_then(|i| name.get(i..).map(|t| (i, t))) {
        Some((i, t)) if t.eq_ignore_ascii_case(EXT) => &name[..i],
        _ => name,
    }
}

/// A stable id for a source — the filename, lowercased and slugged (at most 60 chars, never empty).
pub fn lora_id(name: &str) -> String {
    let mut slug = String::new();
    for c in strip_safetensors(name).to_lowercase().chars() {
        if c.is_ascii_lowercase() || c.is_ascii_digit() {
            slug.push(c);
        } else if !slug.ends_with('-') {
            slug.push('-');
        }
    }
    let id: String = slug.trim_matches('-').chars().take(60).collect();
    if id.is_empty() { "lora".into() } else { id }
}

//! From aipro's tests/lora.test.ts (+ weights.test.ts's shipped-steps data). The compatibility answer comes
//! from the file's own tensor names — every signature was read from a real published adapter.

use std::collections::BTreeMap;

use aipro_media::lora::{BUILTIN_LORAS, LoraFamily, LoraFormat, fingerprint, lora_id, parse_lora_source};

const WAN: &[&str] = &[
    "diffusion_model.blocks.0.cross_attn.k.diff_b",
    "diffusion_model.blocks.0.cross_attn.k.lora_down.weight",
    "diffusion_model.blocks.0.cross_attn.k_img.diff_b",
];
const Z_IMAGE: &[&str] = &[
    "diffusion_model.context_refiner.0.attention.to_k.alpha",
    "diffusion_model.context_refiner.0.attention.to_k.lora_down.weight",
];
const QWEN: &[&str] = &["transformer_blocks.0.attn.add_k_proj.alpha", "transformer_blocks.0.attn.add_q_proj.alpha"];
/// Qwen-Image 2.1 (diffusers naming) — note the second block, which is also SDXL's tell.
const QWEN_21: &[&str] = &[
    "transformer.transformer_blocks.0.img_mlp.gate_layer.lora_A.weight",
    "transformer.transformer_blocks.1.attn.to_k.lora_A.weight",
];
/// A Pony adapter — kohya's SDXL naming, both text encoders present.
const SDXL: &[&str] = &[
    "lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight",
    "lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_k.lora_down.weight",
];
/// The same, UNet-only: no text encoder to give the architecture away.
const SDXL_UNET: &[&str] = &["lora_unet_output_blocks_2_1_transformer_blocks_5_attn2_to_q.lora_down.weight"];
const SD15: &[&str] = &[
    "lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight",
    "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_k.lora_down.weight",
];
/// The official LTX-2.3 distill LoRA — audio blocks give it away outright.
const LTX2: &[&str] = &[
    "diffusion_model.transformer_blocks.0.audio_attn1.to_k.lora_A.weight",
    "diffusion_model.transformer_blocks.1.attn1.to_q.lora_A.weight",
];
/// Video-only LTX-2: no audio keys, and `transformer_blocks.1.` is SDXL's depth signature — the prefix wins.
const LTX2_VIDEO_ONLY: &[&str] = &[
    "diffusion_model.transformer_blocks.1.attn1.to_q.lora_A.weight",
    "diffusion_model.transformer_blocks.1.ff.net.0.proj.lora_B.weight",
];

fn family(keys: &[&str]) -> Option<LoraFamily> {
    fingerprint(keys, &BTreeMap::new()).family
}

fn meta(kv: &[(&str, &str)]) -> BTreeMap<String, String> {
    kv.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

#[test]
fn an_ltx2_adapter_is_ltx2_never_mistaken_for_sdxl_depth() {
    assert_eq!(family(LTX2), Some(LoraFamily::Ltx2));
    assert_eq!(family(LTX2_VIDEO_ONLY), Some(LoraFamily::Ltx2));
}

#[test]
fn each_architecture_is_recognised_from_its_own_tensor_names() {
    assert_eq!(family(WAN), Some(LoraFamily::Wan));
    assert_eq!(family(Z_IMAGE), Some(LoraFamily::ZImage));
    assert_eq!(family(QWEN), Some(LoraFamily::QwenImage));
    assert_eq!(family(QWEN_21), Some(LoraFamily::QwenImage21));
    assert_eq!(fingerprint(QWEN_21, &BTreeMap::new()).models, ["qwen-image-21"]);
    assert_eq!(fingerprint(WAN, &BTreeMap::new()).format, LoraFormat::Kohya);
}

#[test]
fn the_unet_families_are_told_apart_by_name_not_by_shape() {
    assert_eq!(family(SDXL), Some(LoraFamily::Sdxl));
    assert_eq!(family(SD15), Some(LoraFamily::Sd15));
    // No text encoder: the attention depth decides — SD 1.5 has one transformer block per level.
    assert_eq!(family(SDXL_UNET), Some(LoraFamily::Sdxl));
}

#[test]
fn the_trainers_own_title_is_read_out_of_the_file() {
    let title = |kv: &[(&str, &str)]| fingerprint(SDXL, &meta(kv)).title;
    assert_eq!(title(&[("modelspec.title", "Dark Fantasy XL")]), "Dark Fantasy XL");
    assert_eq!(title(&[("ss_output_name", "dark_fantasy")]), "dark_fantasy");
    // modelspec wins where both exist: it is the one written to be read.
    assert_eq!(title(&[("modelspec.title", "Dark Fantasy XL"), ("ss_output_name", "dark_fantasy")]), "Dark Fantasy XL");
    // Plenty of adapters carry no metadata at all, and that is not a fault.
    assert_eq!(title(&[]), "");
    assert_eq!(title(&[("ss_learning_rate", "0.0001")]), "");
}

#[test]
fn the_pasted_link_forms_people_actually_use_all_resolve() {
    let direct = parse_lora_source("https://huggingface.co/owner/repo/resolve/main/a.safetensors").unwrap();
    assert_eq!(direct.name, "a.safetensors");
    // A Hub page link points at /blob/; the bytes live at /resolve/.
    let page = parse_lora_source("https://huggingface.co/owner/repo/blob/main/a.safetensors").unwrap();
    assert!(page.url.contains("/resolve/"), "{}", page.url);
    let short = parse_lora_source("owner/repo:sub/dir/a.safetensors").unwrap();
    assert!(short.url.ends_with("/resolve/main/sub/dir/a.safetensors"), "{}", short.url);
    // Not a model file, and not enough information to fetch one.
    assert_eq!(parse_lora_source("https://example.com/readme.txt"), None);
    assert_eq!(parse_lora_source("owner/repo"), None);
    assert_eq!(parse_lora_source(""), None);
}

#[test]
fn ids_are_stable_filesystem_safe_and_never_empty() {
    assert_eq!(lora_id("Qwen-Image-Lightning-8steps-V1.0.safetensors"), "qwen-image-lightning-8steps-v1-0");
    assert_eq!(lora_id("....safetensors"), "lora");
    assert!(lora_id(&"a".repeat(200)).len() <= 60);
}

#[test]
fn the_shipped_adapters_point_at_models_that_exist_and_cut_steps() {
    assert_eq!(BUILTIN_LORAS.len(), 2);
    for l in BUILTIN_LORAS {
        assert!(!l.urls.is_empty() && l.urls.iter().all(|u| u.ends_with(".safetensors")), "{}", l.id);
        assert!(l.steps > 0, "{} must state the step count it enables", l.id);
        assert!(!l.family.models().is_empty(), "{} fits no catalogue model", l.id);
    }
    // Wan 2.2 is a two-expert MoE: one adapter would leave an expert unpatched.
    let wan = BUILTIN_LORAS.iter().find(|l| l.id == "wan22-4step").unwrap();
    assert_eq!(wan.urls.len(), 2, "the MoE needs both high- and low-noise");
}

/// weights.test.ts: a shipped distillation LoRA's steps, found by its file name.
#[test]
fn a_shipped_distillation_loras_steps_by_its_file_name() {
    let steps = |name: &str| {
        BUILTIN_LORAS.iter().find(|b| b.urls.iter().any(|u| u.ends_with(&format!("/{name}")))).map_or(0, |b| b.steps)
    };
    assert_eq!(steps("Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors"), 8);
    assert_eq!(steps("style.safetensors"), 0);
}

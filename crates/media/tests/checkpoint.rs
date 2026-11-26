//! From aipro's tests/checkpoint.test.ts. A checkpoint is identified by what is inside it, never by its
//! filename: every key list is the shape published checkpoints of that architecture carry.

use aipro_contract::CheckpointFamily;
use aipro_contract::{ModelKind, ModelRole};
use aipro_media::checkpoint::{checkpoint_id, checkpoint_spec, fingerprint_checkpoint, is_checkpoint_id};

const SD15: &[&str] = &[
    "model.diffusion_model.input_blocks.0.0.weight",
    "model.diffusion_model.output_blocks.5.1.proj_out.weight",
    "cond_stage_model.transformer.text_model.encoder.layers.0.mlp.fc1.weight",
    "first_stage_model.decoder.conv_in.weight",
];
const SD21: &[&str] = &[
    "model.diffusion_model.input_blocks.0.0.weight",
    "cond_stage_model.model.transformer.resblocks.0.attn.in_proj_weight",
];
const SDXL: &[&str] = &[
    "model.diffusion_model.input_blocks.0.0.weight",
    "conditioner.embedders.0.transformer.text_model.final_layer_norm.weight",
    "conditioner.embedders.1.model.transformer.resblocks.0.mlp.c_fc.weight",
];
const SD3: &[&str] = &[
    "model.diffusion_model.joint_blocks.0.context_block.attn.qkv.weight",
    "model.diffusion_model.x_embedder.proj.weight",
];
const FLUX: &[&str] = &[
    "model.diffusion_model.double_blocks.0.img_attn.qkv.weight",
    "model.diffusion_model.single_blocks.0.linear1.weight",
];
const LTX: &[&str] =
    &["model.diffusion_model.transformer_blocks.0.attn1.to_k.weight", "model.diffusion_model.scale_shift_table"];
/// Real keys of an LTX-2.3 22B merge packaged for ComfyUI: told from LTX-Video only by its audio half.
const LTX2: &[&str] = &[
    "model.diffusion_model.av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_1.weight",
    "model.diffusion_model.transformer_blocks.0.attn1.to_k.weight",
    "model.diffusion_model.transformer_blocks.0.audio_attn1.to_k.weight",
    "model.diffusion_model.scale_shift_table",
    "vae.per_channel_statistics.mean-of-means",
    "audio_vae.per_channel_statistics.mean-of-means",
    "vocoder.bwe_generator.weight",
];
const COMFY_FP8: &[&str] = &[
    "model.diffusion_model.transformer_blocks.0.attn1.to_k.weight_scale",
    "model.diffusion_model.transformer_blocks.0.attn1.to_k.comfy_quant",
];

#[test]
fn each_architecture_is_recognised_from_its_own_discriminator() {
    use CheckpointFamily::*;
    use ModelKind::{I2v, T2i};
    let cases = [
        (Sd15, SD15, "StableDiffusionPipeline", T2i),
        (Sd21, SD21, "StableDiffusionPipeline", T2i),
        (Sdxl, SDXL, "StableDiffusionXLPipeline", T2i),
        (Sd3, SD3, "StableDiffusion3Pipeline", T2i),
        (Flux, FLUX, "FluxPipeline", T2i),
        (Ltx, LTX, "LTXImageToVideoPipeline", I2v),
    ];
    for (family, keys, pipeline, kind) in cases {
        let info = fingerprint_checkpoint(keys);
        assert_eq!(info.family, family);
        assert_eq!(info.pipeline, pipeline, "{family:?} pipeline");
        assert_eq!(info.kind, kind, "{family:?} kind");
        assert_eq!(info.unsupported, "", "{family:?} must be loadable");
    }
}

#[test]
fn sdxl_is_not_mistaken_for_sd15_whose_unet_keys_it_shares() {
    assert_eq!(fingerprint_checkpoint(&[SD15, SDXL].concat()).family, CheckpointFamily::Sdxl);
}

#[test]
fn an_unrecognised_file_is_named_and_refused_never_guessed_at() {
    let info = fingerprint_checkpoint(&["some.random.tensor", "another.weight"]);
    assert_eq!(info.family, CheckpointFamily::Unknown);
    assert_eq!(info.pipeline, "");
    assert!(!info.unsupported.is_empty(), "it must say why it cannot be loaded");
    // A spec is still produced, so the table can show the file and the reason.
    let spec = checkpoint_spec("mystery.safetensors", "/tmp/m", 100, &info);
    assert_eq!(spec.spec.pipeline, "");
    assert!(spec.spec.note.contains("no architecture"), "{}", spec.spec.note);
}

#[test]
fn a_checkpoint_describes_itself_exactly_like_a_catalogue_model() {
    let info = fingerprint_checkpoint(SDXL);
    let path = "/models/checkpoints/dreamy-v4.safetensors";
    let s = checkpoint_spec("dreamy-v4.safetensors", path, 6_900_000_000, &info).spec;
    assert_eq!(s.id, checkpoint_id("dreamy-v4.safetensors"));
    assert!(is_checkpoint_id(&s.id));
    assert_eq!(s.name, "dreamy-v4", "the .safetensors suffix is noise");
    assert_eq!(s.role, Some(ModelRole::Image));
    assert_eq!(s.kind, ModelKind::T2i);
    // Nothing to download: the weights are the file that is already there.
    assert_eq!(s.repo, "");
    assert!(s.single_file.unwrap().ends_with("dreamy-v4.safetensors"));
    // The geometry and ETA maths need these, so they must be real numbers.
    assert!(s.max_pixels > 0 && s.size_multiple > 0);
    assert!(s.steps > 0 && s.sec_per_mp_step > 0.0);
}

#[test]
fn a_video_checkpoint_carries_the_frame_constraints_a_clip_needs() {
    let s = checkpoint_spec("ltx-custom.safetensors", "/tmp/ltx.safetensors", 1, &fingerprint_checkpoint(LTX)).spec;
    assert_eq!(s.role, Some(ModelRole::Video));
    assert!(s.fps.unwrap_or(0) > 0, "a clip cannot be planned without a frame rate");
    assert!(s.frame_multiple.unwrap_or(0) > 0);
    assert!(s.max_frames.unwrap_or(0) > 0);
}

#[test]
fn ltx2_is_not_mistaken_for_ltx_video_which_cannot_load_it() {
    let info = fingerprint_checkpoint(LTX2);
    assert_eq!(info.family, CheckpointFamily::Ltx2);
    assert_eq!(info.pipeline, "LTX2ImageToVideoPipeline");
    // LTX-Video's config describes a different model, so even the download would be wrong.
    assert_eq!(info.config_repo, "Lightricks/LTX-2");
    // …and 0.9.x still resolves to itself, with no audio half to confuse it.
    let ltx = fingerprint_checkpoint(&["transformer_blocks.0.attn1.to_k.weight", "scale_shift_table"]);
    assert_eq!(ltx.family, CheckpointFamily::Ltx);
    assert_eq!(ltx.pipeline, "LTXImageToVideoPipeline");
}

#[test]
fn comfyui_float8_loads_for_ltx2_and_is_refused_everywhere_else() {
    let ltx2 = fingerprint_checkpoint(&[LTX2, COMFY_FP8].concat());
    assert_eq!(ltx2.family, CheckpointFamily::Ltx2);
    assert_eq!(ltx2.unsupported, "", "the LTX-2 loader dequantises this");
    let sdxl = fingerprint_checkpoint(&[
        "conditioner.embedders.1.model.ln_final.weight",
        "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn1.to_k.weight",
        "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn1.to_k.weight_scale",
    ]);
    assert_eq!(sdxl.family, CheckpointFamily::Sdxl, "still named — it is not unrecognised");
    assert!(sdxl.unsupported.contains("ComfyUI"), "{}", sdxl.unsupported);
}

#[test]
fn an_ltx2_checkpoint_declares_the_encoder_it_cannot_contain() {
    let info = fingerprint_checkpoint(LTX2);
    let s = checkpoint_spec("ltx2eros.safetensors", "/tmp/ltx2eros.safetensors", 29_000_000_000, &info).spec;
    assert_eq!(s.companions, Some(vec!["ltx2-support".to_string()]));
    // 19-22B does not fit a 24 GB card: the row says so before it is picked.
    assert!(s.streams);
    assert!(s.multi_gpu);
    // One pass, whole clip — segmenting would cut its soundtrack at every seam.
    assert_eq!(s.max_frames, Some(241));
    // An SDXL checkpoint needs nothing: CLIP is small enough to be inside it.
    let info = fingerprint_checkpoint(&["conditioner.embedders.1.model.ln_final.weight"]);
    let sdxl = checkpoint_spec("pony.safetensors", "/tmp/pony.safetensors", 6_900_000_000, &info).spec;
    assert_eq!(sdxl.companions, None);
    assert!(!sdxl.streams);
}

#[test]
fn a_checkpoint_that_cannot_load_says_so_on_the_spec_not_just_in_prose() {
    let info = fingerprint_checkpoint(&[
        "conditioner.embedders.1.model.ln_final.weight",
        "lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_k.weight_scale",
    ]);
    let packed = checkpoint_spec("styled.safetensors", "/tmp/styled.safetensors", 6_900_000_000, &info);
    assert_eq!(packed.base_family, Some(CheckpointFamily::Sdxl), "still identified");
    assert!(packed.unsupported.as_deref().is_some_and(|u| u.contains("ComfyUI")), "{:?}", packed.unsupported);
    // A checkpoint that CAN load carries no reason at all — the field is the whole signal.
    let info = fingerprint_checkpoint(&["conditioner.embedders.1.model.ln_final.weight"]);
    let plain = checkpoint_spec("pony.safetensors", "/tmp/pony.safetensors", 6_900_000_000, &info);
    assert_eq!(plain.unsupported, None);
}

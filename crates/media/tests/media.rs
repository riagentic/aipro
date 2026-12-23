//! From aipro's tests/media.test.ts: the catalogue, what a model renders, the engine's jobs.

use std::collections::{BTreeMap, BTreeSet};

use aipro_contract::{Cap, Input, Quality};
use aipro_media::catalog::{CATALOG, Entry};
use aipro_media::media::{MEDIA, media_input};
use aipro_media::media_catalog::{I2V_MODELS, T2I_MODELS, comfy_parts, model_by_id, renders_whole, wants_file};
use aipro_media::media_job::{
    ComfyDirs, Params, Where, audio_job, convert_job, image_job, seed_of, speech_job, tool_job, video_job,
};
use aipro_media::media_plan::{Shape, Size, frame_plan, model_size, native_size};
use serde_json::{Value, json};

fn entry(id: &str) -> &'static Entry {
    MEDIA.iter().find(|e| e.id == id).unwrap()
}
fn params(v: Value) -> Params {
    serde_json::from_value(v).unwrap()
}
fn input(v: Value) -> Input {
    serde_json::from_value(v).unwrap()
}
fn dir_of(id: &str) -> String {
    format!("/m/{id}")
}
fn lora_path(n: &str) -> String {
    format!("/l/{n}")
}
fn lora_steps(ns: &[String]) -> u64 {
    if ns.iter().any(|n| n == "fast.safetensors") { 4 } else { 0 }
}
fn place() -> Where<'static> {
    Where {
        dir_of: &dir_of,
        out: "/o/x".into(),
        comfy: Some(ComfyDirs { dir: "/c".into(), work: "/w".into() }),
        lora_path: &lora_path,
        lora_steps: &lora_steps,
    }
}
fn v(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|x| x.to_string()).collect()
}
const HD: Size = Size { width: 1280, height: 720 };

#[test]
fn every_media_task_has_a_model_aipro_can_get() {
    let tasks: BTreeSet<_> = CATALOG.iter().flat_map(|e| e.tasks.iter().map(|t| t.as_str())).collect();
    for t in [Cap::Image, Cap::Video, Cap::Audio, Cap::Speech] {
        assert!(tasks.contains(t.as_str()), "{t:?}");
        assert!(MEDIA.iter().any(|e| e.tasks.contains(&t) && e.snaps.as_ref().is_some_and(|s| !s.is_empty())), "{t:?}");
    }
}

#[test]
fn every_media_models_parts_are_entries_it_can_fetch() {
    let ids: BTreeSet<_> = MEDIA.iter().map(|e| e.id.as_str()).collect();
    for e in MEDIA.iter() {
        let spec = &e.media.as_ref().unwrap().spec;
        assert_eq!(spec.spec.id, e.id);
        assert_eq!(e.snaps.as_ref().unwrap()[0].repo, e.repo, "{}", e.id);
        for n in e.needs.iter().flatten() {
            assert!(ids.contains(n.as_str()), "{} needs {n}", e.id);
        }
        // a ComfyUI model's files are each one it (or a companion) downloads
        if spec.spec.backend.is_some() && !e.tasks.is_empty() {
            comfy_parts(spec).unwrap();
        }
    }
    // Kokoro is the speech engine's — never loaded twice
    assert!(!ids.contains("kokoro-82m"));
}

#[test]
fn t2v_file_rules_only_exact_denies_prefixes_duplicate_formats() {
    let none: &[String] = &[];
    assert!(wants_file("transformer/a.safetensors", &v(&["assets/"]), none, none, none));
    assert!(!wants_file("assets/x.png", &v(&["assets/"]), none, none, none));
    assert!(!wants_file("vae/x.bin", none, none, none, none));
    assert!(wants_file("s3gen.pt", none, &v(&[".pt"]), none, none));
    assert!(!wants_file("x.safetensors", none, none, &v(&["x.safetensors"]), none));
    assert!(wants_file("a", &v(&["a"]), none, none, &v(&["a"]))); // only wins
    assert!(!wants_file("b", none, none, none, &v(&["a"])));
}

#[test]
fn media_tiers_edits_by_name_and_fit() {
    let m = |id| entry(id).media.as_ref().unwrap();
    assert_eq!(m("z-image-turbo").tier, Quality::Low); // Fastest
    assert_eq!(m("qwen-image-21").edits, Some(true));
    assert!(m("kroma").by_name == Some(true) && m("echomimic-v3").by_name == Some(true));
    let tiers: Vec<_> = ["chatterbox-mtl", "xtts-v2", "mms-deu"].map(|id| m(id).tier).into();
    assert_eq!(tiers, [Quality::Best, Quality::Normal, Quality::Low]);
    // the GPU memory it holds, not the download: 32.7 GB on disk, 13 GB on the card
    assert_eq!((entry("z-image-turbo").size_b, m("z-image-turbo").need_b), (32_700_000_000, 13_000_000_000));
}

#[test]
fn media_input_what_each_task_needs() {
    let plain = |t, i| media_input(t, &input(i), false, false);
    assert_eq!(plain(Cap::Image, json!({ "prompt": "a cat" })), None);
    assert!(plain(Cap::Image, json!({})).unwrap().contains("takes { prompt"));
    assert!(plain(Cap::Image, json!({ "prompt": "red", "image": "/a.png" })).unwrap().contains("edit: true"));
    assert_eq!(media_input(Cap::Image, &input(json!({ "prompt": "red", "image": "/a.png" })), true, false), None);
    assert_eq!(plain(Cap::Video, json!({ "prompt": "waves" })), None);
    let talk = |i| media_input(Cap::Video, &input(i), false, true);
    assert!(talk(json!({ "image": "/a.png" })).unwrap().contains("audio: the spoken line"));
    assert_eq!(talk(json!({ "image": "/a.png", "audio": "/a.wav" })), None);
    assert_eq!(plain(Cap::Audio, json!({ "video": "/a.mp4" })), None);
    assert!(plain(Cap::Audio, json!({})).unwrap().contains("takes { prompt"));
    assert!(plain(Cap::Speech, json!({})).unwrap().contains("takes { text"));
}

#[test]
fn media_input_upscale_interpolate_convert() {
    let plain = |t, i| media_input(t, &input(i), false, false);
    assert_eq!(plain(Cap::Upscale, json!({ "image": "/a.png" })), None);
    assert_eq!(plain(Cap::Upscale, json!({ "video": "/a.mp4" })), None);
    assert_eq!(plain(Cap::Mesh, json!({ "image": "/a.png" })), None);
    assert!(plain(Cap::Mesh, json!({ "video": "/a.mp4" })).unwrap().contains("{ image }"));
    assert!(plain(Cap::Upscale, json!({})).unwrap().contains("{ image } or { video }"));
    assert!(plain(Cap::Interpolate, json!({ "image": "/a.png" })).unwrap().contains("video"));
    assert!(plain(Cap::Convert, json!({ "audio": "/a.wav" })).unwrap().contains("voice"));
    assert_eq!(plain(Cap::Convert, json!({ "audio": "/a", "voice": "/v" })), None);
}

// ── what a model renders (moved from t2v) ─────────────────────────────

#[test]
fn native_size_within_the_budget_on_the_grid_aspect_kept() {
    for m in T2I_MODELS.iter().chain(I2V_MODELS.iter()).map(|m| &m.spec) {
        for asked in [Size { width: 3840, height: 2160 }, Size { width: 720, height: 1280 }] {
            let (n, _) = native_size(asked, m);
            assert!((n.width * n.height) as f64 <= m.max_pixels as f64 * 1.06, "{} over budget", m.id);
            assert_eq!(n.width % m.size_multiple, 0, "{}", m.id);
            assert_eq!(n.height % m.size_multiple, 0, "{}", m.id);
            let want = asked.width as f64 / asked.height as f64;
            assert!((n.width as f64 / n.height as f64 - want).abs() / want < 0.06, "{}", m.id);
        }
    }
    let (_, upscale) = native_size(Size { width: 426, height: 240 }, &model_by_id("hunyuan15-i2v-480p-fast").spec);
    assert!(!upscale);
}

#[test]
fn a_models_pixel_floor_renders_small_asks_bigger_never_an_upscale() {
    let mut m = model_by_id("z-image-turbo").spec.clone();
    (m.max_pixels, m.min_pixels, m.size_multiple) = (4_200_000, Some(1_000_000), 32);
    let (n, upscale) = native_size(Size { width: 480, height: 854 }, &m);
    assert!(n.width * n.height >= 950_000);
    assert!(!upscale);
}

#[test]
fn model_size_the_whole_budget_in_the_asked_shape() {
    let m = &model_by_id("z-image-turbo").spec;
    let s = model_size(m, Shape::Square);
    assert_eq!(s.width, s.height);
    assert!(s.width * s.height <= m.max_pixels);
    let p = model_size(m, Shape::Portrait);
    assert!(p.height > p.width);
}

#[test]
fn frame_plans_on_each_models_grid_under_its_cap_long_enough() {
    for m in I2V_MODELS.iter().map(|m| &m.spec) {
        for secs in [1.0, 5.0, 10.0, 60.0] {
            let p = frame_plan(secs, m);
            let mult = m.frame_multiple.unwrap_or(8);
            assert_eq!(p.frames_per_segment % mult, 1 % mult, "{}", m.id);
            assert!(renders_whole(m) || p.frames_per_segment <= m.max_frames.unwrap_or(u64::MAX));
            assert_eq!(p.frames, 1 + p.segments * (p.frames_per_segment - 1));
            let fps = p.fps as f64;
            assert!(p.frames as f64 / fps >= secs - 1.0 / fps, "{} @{secs}s short", m.id);
        }
    }
    // Wan 2.2 (16 fps, cap 81): 11 s is three passes of 61, not of 81
    let w = frame_plan(11.0, &model_by_id("wan22-i2v-a14b").spec);
    assert_eq!([w.segments, w.frames_per_segment, w.frames], [3, 61, 181]);
    // LTX-2's soundtrack cannot be cut at a seam: one pass
    assert_eq!(frame_plan(10.0, &model_by_id("ltx2-dev-fp8").spec).segments, 1);
}

// ── the engine's jobs ─────────────────────────────────────────────────

#[test]
fn image_job_defaults_the_size_it_renders_loras_by_name() {
    let (e, w) = (entry("z-image-turbo"), place());
    let p = params(json!({ "loras": [{ "name": "detail.safetensors", "strength": 0.6 }] }));
    let (job, size) = image_job(e, &input(json!({ "prompt": "a fox" })), &p, 7, &w, None).unwrap();
    assert_eq!(job.op, "image");
    assert_eq!(job.steps, 8.0);
    assert_eq!(job.seed, 7);
    assert_eq!(job.path, "/m/z-image-turbo");
    assert_eq!(
        serde_json::to_value(&job.loras).unwrap(),
        json!([{ "path": "/l/detail.safetensors", "strength": 0.6 }])
    );
    assert_eq!([job.width, job.height], [size.width, size.height]);
    assert_eq!(job.target_width, job.width); // the app enlarges, not aipro
    assert_eq!(job.quant_mode, "");
    let x = input(json!({ "prompt": "x" }));
    let err = |p| image_job(e, &x, &params(p), 1, &w, None).unwrap_err();
    assert!(err(json!({ "loras": [{ "name": "../x" }] })).contains("not a LoRA name"));
    assert!(err(json!({ "quant": "int3" })).contains("quant is one of"));
    let (_, big) = image_job(e, &x, &params(json!({ "width": 3840, "height": 2160 })), 1, &w, None).unwrap();
    assert!(big.upscale && big.asked.width == 3840);
}

#[test]
fn image_job_a_comfyui_models_files_by_role() {
    let (job, _) =
        image_job(entry("kroma"), &input(json!({ "prompt": "x" })), &Params::new(), 1, &place(), None).unwrap();
    assert!(job.comfy.unwrap().files.values().all(|p| p.starts_with("/m/")));
}

#[test]
fn video_job_a_long_clip_as_passes_the_models_own_sound() {
    let w = place();
    let rain = input(json!({ "prompt": "rain", "image": "/i.png" }));
    let wave = input(json!({ "prompt": "waves", "image": "/i.png" }));
    let (wan, ..) = video_job(entry("wan22-i2v-a14b"), &wave, &params(json!({ "seconds": 11 })), 1, &w, HD).unwrap();
    assert_eq!([wan.segments, wan.frames_per_segment], [3, 61]);
    assert!(!wan.audio);
    let (ltx, ..) = video_job(entry("ltx2-dev-fp8"), &rain, &params(json!({ "seconds": 5 })), 1, &w, HD).unwrap();
    assert!(ltx.audio);
    assert_eq!(ltx.support_path, "/m/ltx2-support");
    let (mute, ..) = video_job(entry("ltx2-dev-fp8"), &rain, &params(json!({ "sound": false })), 1, &w, HD).unwrap();
    assert!(!mute.audio);
}

#[test]
fn video_job_lip_sync_is_driven_by_the_spoken_line() {
    let i = input(json!({ "image": "/face.png", "audio": "/line.wav" }));
    let size = Size { width: 512, height: 768 };
    let (job, ..) = video_job(entry("echomimic-v3"), &i, &Params::new(), 1, &place(), size).unwrap();
    assert_eq!(job.speech_path.as_deref(), Some("/line.wav"));
    assert_eq!(job.base_path, "/m/wan21-fun-1p3b");
    assert_eq!(job.audio_encoder_path, "/m/wav2vec2-cn");
}

#[test]
fn audio_job_the_soundtrack_model_with_its_parts() {
    let j = audio_job(entry("mmaudio"), &input(json!({ "video": "/c.mp4" })), &Params::new(), &place());
    assert_eq!(j.op, "audio");
    let parts = BTreeMap::from([
        ("mmaudio-clip".to_string(), "/m/mmaudio-clip".to_string()),
        ("mmaudio-vocoder".to_string(), "/m/mmaudio-vocoder".to_string()),
    ]);
    assert_eq!(j.model.parts, parts);
}

#[test]
fn speech_job_a_voice_id_a_speaker_a_recording_a_language() {
    let (x, w, none) = (entry("xtts-v2"), place(), Params::new());
    let named = speech_job(x, &input(json!({ "text": "ahoj", "voice": "xtts:cs:Ana Florence" })), &none, &w, false);
    assert_eq!(named.speech_model.engine, "xtts");
    assert_eq!(named.speech_model.handle, "Ana Florence");
    assert_eq!(named.speech_model.code, "cs");
    let zh = speech_job(x, &input(json!({ "text": "你好", "lang": "zh" })), &none, &w, false);
    assert_eq!(zh.speech_model.code, "zh-cn");
    let clone = speech_job(x, &input(json!({ "text": "hi", "voice": "/me.wav" })), &none, &w, true);
    assert_eq!(clone.speech_model.handle, "/me.wav");
    let mms =
        speech_job(entry("mms-deu"), &input(json!({ "text": "hallo" })), &params(json!({ "speed": 0.9 })), &w, false);
    assert_eq!((mms.speech_model.engine, mms.speech_model.code.as_str(), mms.rate), ("mms", "deu", 0.9));
    assert_eq!(entry("mms-deu").langs, Some(v(&["de"])));
}

#[test]
fn seed_of_the_apps_else_a_fresh_one() {
    assert_eq!(seed_of(&params(json!({ "seed": 42.9 })), || 0.5), 42);
    assert_eq!(seed_of(&Params::new(), || 0.5), 1 << 30);
}

#[test]
fn a_distillation_lora_sets_its_steps_and_turns_cfg_off_unless_asked() {
    let (e, w, x) = (entry("z-image-turbo"), place(), input(json!({ "prompt": "x" })));
    let loras = json!([{ "name": "fast.safetensors" }]);
    let (fast, _) = image_job(e, &x, &params(json!({ "loras": loras })), 1, &w, None).unwrap();
    assert_eq!([fast.steps, fast.guidance], [4.0, 1.0]);
    let mine = params(json!({ "loras": loras, "steps": 9, "guidance": 2 }));
    let (mine, _) = image_job(e, &x, &mine, 1, &w, None).unwrap();
    assert_eq!([mine.steps, mine.guidance], [9.0, 2.0]);
}

#[test]
fn tool_job_seedvr2_and_rife_through_comfyui_values_clamped() {
    let w = place();
    let up = tool_job(entry("seedvr2-7b"), &input(json!({ "video": "/v.mp4" })), &params(json!({ "scale": 9 })), 7, &w)
        .unwrap();
    assert_eq!((up.op, up.video, up.scale, up.seed), ("upscale", true, 4.0, 7));
    let files = BTreeMap::from([
        ("unet".to_string(), "/m/seedvr2-7b/diffusion_models/seedvr2_7b_fp8_e4m3fn.safetensors".to_string()),
        ("vae".to_string(), "/m/seedvr2-7b/vae/seedvr2_ema_vae_fp16.safetensors".to_string()),
    ]);
    assert_eq!(up.comfy.unwrap().files, files);
    let img = tool_job(entry("seedvr2-7b"), &input(json!({ "image": "/a.png" })), &Params::new(), 1, &w).unwrap();
    assert_eq!((img.video, img.scale, img.source.as_str()), (false, 2.0, "/a.png"));
    let rife =
        tool_job(entry("rife-426"), &input(json!({ "video": "/v.mp4" })), &params(json!({ "multiplier": 1 })), 1, &w)
            .unwrap();
    assert_eq!((rife.op, rife.multiplier), ("interpolate", 2));
    assert_eq!(rife.comfy.unwrap().files["interp"], "/m/rife-426/frame_interpolation/rife_v4.26.safetensors");
}

#[test]
fn tool_job_trellis2_its_files_and_birefnets_values_clamped() {
    let w = place();
    let ask = |p| tool_job(entry("trellis-2"), &input(json!({ "image": "/a.png" })), &params(p), 7, &w).unwrap();
    let j = ask(json!({}));
    assert_eq!((j.op, j.source.as_str(), j.faces, j.texture, j.seed), ("mesh", "/a.png", 200_000, 2048, 7));
    let files = j.comfy.unwrap().files;
    assert_eq!(
        files.keys().map(String::as_str).collect::<Vec<_>>(),
        ["clip_vision", "color_vae", "cutout", "unet", "vae"]
    );
    assert_eq!(files["cutout"], "/m/birefnet/background_removal/birefnet.safetensors");
    let j = ask(json!({ "faces": 9e9, "texture": 3000 }));
    assert_eq!((j.faces, j.texture), (500_000, 4096));
    let j = ask(json!({ "faces": 1, "texture": 1 }));
    assert_eq!((j.faces, j.texture), (5_000, 1024));
    assert_eq!(entry("trellis-2").tasks, [Cap::Mesh]);
}

#[test]
fn convert_job_chatterboxs_own_folder_both_recordings() {
    let j =
        convert_job(entry("chatterbox-mtl"), &input(json!({ "audio": "/said.wav", "voice": "/her.wav" })), &place());
    assert_eq!((j.op, j.audio.as_str(), j.voice.as_str()), ("convert", "/said.wav", "/her.wav"));
    assert_eq!(j.speech_model.path, "/m/chatterbox-mtl");
    assert!(entry("chatterbox-mtl").tasks.contains(&Cap::Convert));
}

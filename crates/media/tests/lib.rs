//! colorize (aipro's tests/lib.test.ts), llama_assets (tests/engine.test.ts), and image sniffing.

use std::collections::BTreeMap;

use aipro_media::catalog::{Gpus, llama_assets};
use aipro_media::colorize::{ColorizeStage, ColorizeStep, bad_colorize, colorize_step, probe_secs};
use aipro_media::imagemeta::{ImageFormat, ImageMeta, extension_for, image_meta};
use serde_json::{Value, json};

#[test]
fn colorize_cli_lines_to_one_overall_fraction_bad_values_named() {
    let probe = ColorizeStep { stage: ColorizeStage::Probe, pct: 0.0, note: "reading the video".into() };
    assert_eq!(colorize_step("Probing video..."), Some(probe));
    assert_eq!(probe_secs("  1920x1080 @ 25.00fps, 5.0s, ~126 frames"), Some(5.0));
    let half = colorize_step("Stabilize [███░░░] 50% | 64/128 | ETA: 0m12s").unwrap();
    assert_eq!(half.stage, ColorizeStage::Propagate);
    assert!((half.pct - (0.48 + 0.47 / 2.0)).abs() < 1e-9);
    assert_eq!(half.note, "carrying colour 64/128");
    assert_eq!(colorize_step("Done! Output: x.mp4").map(|s| s.pct), Some(1.0));
    assert_eq!(colorize_step("  7.8% of 129 frames: propagation reads…"), None);
    let p = |v: Value| serde_json::from_value::<BTreeMap<String, Value>>(v).unwrap();
    assert_eq!(bad_colorize(&p(json!({ "quality": "best", "input_size": 1024 }))), None);
    assert!(bad_colorize(&p(json!({ "ddcolor_model": "x" }))).unwrap().starts_with("ddcolor_model"));
}

const B: &str = "b9000";

fn names() -> Vec<String> {
    [
        format!("llama-{B}-bin-ubuntu-x64.tar.gz"),
        format!("llama-{B}-bin-ubuntu-vulkan-x64.tar.gz"),
        format!("llama-{B}-bin-ubuntu-cuda-12.8-x64.tar.gz"),
        format!("cudart-llama-{B}-bin-ubuntu-cuda-12.8-x64.tar.gz"),
        format!("llama-{B}-bin-ubuntu-cuda-13.4-x64.tar.gz"),
    ]
    .into()
}

#[test]
fn llama_assets_newest_cuda_the_driver_runs_plus_its_runtime() {
    let n = names();
    assert_eq!(llama_assets(&n, Gpus { cuda: 13.2, other: false }), [n[2].clone(), n[3].clone()]);
    assert_eq!(llama_assets(&n, Gpus { cuda: 13.4, other: false }), [n[4].clone()]);
}

#[test]
fn llama_assets_vulkan_on_other_gpus_else_cpu() {
    let n = names();
    assert_eq!(llama_assets(&n, Gpus { cuda: 0.0, other: true }), [n[1].clone()]);
    assert_eq!(llama_assets(&n, Gpus { cuda: 0.0, other: false }), [n[0].clone()]);
    assert!(llama_assets(&n[2..], Gpus { cuda: 11.8, other: false }).is_empty());
}

#[test]
fn image_meta_reads_each_format_and_refuses_the_rest() {
    let png = [b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR".as_slice(), &640u32.to_be_bytes(), &480u32.to_be_bytes()].concat();
    let gif = [b"GIF89a".as_slice(), &320u16.to_le_bytes(), &200u16.to_le_bytes()].concat();
    let vp8x = [b"RIFF\0\0\0\0WEBPVP8X\0\0\0\0\0\0\0\0".as_slice(), &[0x7f, 0x07, 0, 0x37, 0x04, 0]].concat();
    let app0 = [0xff, 0xe0, 0, 4, 0, 0];
    let sof0 = [0xff, 0xc0, 0, 17, 8, 0x02, 0xd0, 0x05, 0x00, 3, 0, 0];
    let jpeg = [[0xff, 0xd8].as_slice(), &app0, &sof0].concat();
    let m = |format, width, height| Some(ImageMeta { format, width, height });
    assert_eq!(image_meta(&png), m(ImageFormat::Png, 640, 480));
    assert_eq!(image_meta(&gif), m(ImageFormat::Gif, 320, 200));
    assert_eq!(image_meta(&vp8x), m(ImageFormat::Webp, 1920, 1080));
    assert_eq!(image_meta(&jpeg), m(ImageFormat::Jpeg, 1280, 720));
    // too small, truncated, not an image
    let tiny = [b"GIF89a".as_slice(), &8u16.to_le_bytes(), &8u16.to_le_bytes()].concat();
    assert_eq!(image_meta(&tiny), None);
    assert_eq!(image_meta(&png[..20]), None);
    assert_eq!(image_meta(b"hello, world"), None);
    assert_eq!(extension_for(ImageFormat::Jpeg), "jpg");
}

//! The model each task uses unless the user chose another (Default Models tab). Picked by measurement
//! and review; a task left out is picked automatically. A default not on this machine is skipped.

use std::collections::BTreeMap;

use aipro_contract::{Quality, TaskId};

/// Hy-MT2 30B-A3B: a translation model that kept its general skills. On the curation suite
/// (2026-10-24, English and Czech): translation 26 good · 4 slips · 0 wrong of 30 (best of six models),
/// exact summaries, clean spellcheck, labels 6/6 — at ~180 tok/s on one GPU.
const HY_MT2_30B: &str = "llama/Hy-MT2-30B-A3B-Q4_K_M";

/// Qwen3.8 27B: LiveCodeBench v6 90.3, SWE-bench Pro 61.7; Q4 fits one GPU beside Hy-MT2, Q8 fits both.
const QWEN38_27B_Q4: &str = "llama/Qwen3.8-27B-UD-Q4_K_XL";
/// GPQA Diamond 89.2 at Q8 — the best that runs on the GPUs alone.
const QWEN38_27B_Q8: &str = "llama/Qwen3.8-27B-UD-Q8_K_XL";

/// Qwen3.8-Flash-Next: GPQA Diamond 91.7 — the best of the family, and it needs Strata's GPU + RAM
/// engine (aipro_runners::strata) to run at speed.
const QWEN38_FLASH_NEXT: &str = "llama/Qwen3.8-Flash-Next-UD-Q4_K_XL";

/// Left out: picked by quality and language (speech.say — a voice per language; audio.music — one
/// engine).
pub const RECOMMENDED: &[(TaskId, &str)] = &[
    (TaskId::TextChat, HY_MT2_30B),
    (TaskId::TextTranslate, HY_MT2_30B),
    (TaskId::TextClassify, HY_MT2_30B),
    (TaskId::TextCode, QWEN38_27B_Q4),
    (TaskId::TextReason, QWEN38_27B_Q8),
    // 7/8 on the vision check (cs + en: OCR, receipt, chart, table, UI, count), and fits beside
    // Hy-MT2; gemma-4 26B (7/8) serves quality "best".
    (TaskId::VisionRead, "llama/gemma-3-12b-it-Q8_0"),
    (TaskId::ImageGenerate, "media/z-image-turbo"),
    (TaskId::ImageEdit, "media/qwen-image-21"),
    (TaskId::ImageColorize, "colorize/ddcolor"),
    (TaskId::VideoGenerate, "media/ltx25-distilled"),
    (TaskId::VideoAnimate, "media/wan22-i2v-a14b"),
    (TaskId::VideoTalk, "media/echomimic-v3"),
    // bw2col's default: DDColor anchors + ColorMNet carrying colour through each scene (5 s of 1080p:
    // 52 s, 7.5 GB on one GPU).
    (TaskId::VideoColorize, "colorize/propagation"),
    (TaskId::SpeechTranscribe, "whisper/ggml-large-v3-turbo"),
    (TaskId::SpeechClone, "media/chatterbox-mtl"),
    // The clone voice's own converter: no second model in memory.
    (TaskId::SpeechConvert, "media/chatterbox-mtl"),
    (TaskId::AudioEffects, "media/mmaudio"),
    // One diffusion step, image or clip, frames kept consistent (ComfyUI).
    (TaskId::ImageUpscale, "media/seedvr2-7b"),
    (TaskId::VideoUpscale, "media/seedvr2-7b"),
    (TaskId::VideoInterpolate, "media/rife-426"),
    // Zero-shot: no training on the user's data; 120M, on the CPU.
    (TaskId::DataForecast, "forecast/chronos-2"),
];

/// The model each task uses at a quality — the profiles the Default Models tab shows. A task left out
/// is picked automatically (`pick`); the user's own choice for the task replaces every profile.
pub const TIERED: &[(TaskId, Quality, &str)] = &[
    // Coding and reasoning, fastest to best: Hy-MT2 keeps its general skills at ~180 tok/s on one GPU;
    // Qwen3.8 27B is the coding/reasoning step up; Flash-Next (Strata: GPU + RAM) only where "best" is
    // asked.
    (TaskId::TextCode, Quality::Low, HY_MT2_30B),
    (TaskId::TextCode, Quality::Normal, QWEN38_27B_Q4),
    (TaskId::TextCode, Quality::Best, QWEN38_FLASH_NEXT),
    (TaskId::TextReason, Quality::Low, HY_MT2_30B),
    (TaskId::TextReason, Quality::Normal, QWEN38_27B_Q8),
    (TaskId::TextReason, Quality::Best, QWEN38_FLASH_NEXT),
    // 7/8 on the vision check, 0.5–1.2 s an image; Qwen3.8 27B: 5/8.
    (TaskId::VisionRead, Quality::Best, "llama/gemma-4-26B-A4B-it-UD-Q8_K_XL"),
];

/// The recommended model for a task.
pub fn recommended(t: TaskId) -> Option<&'static str> {
    RECOMMENDED.iter().find(|r| r.0 == t).map(|r| r.1)
}

/// The profile's model for a task at a quality.
pub fn tiered(t: TaskId, q: Quality) -> Option<&'static str> {
    TIERED.iter().find(|r| r.0 == t && r.1 == q).map(|r| r.2)
}

/// The default per task: the user's choice over the recommended one.
pub fn defaults(chosen: &BTreeMap<TaskId, String>) -> BTreeMap<TaskId, String> {
    let mut out: BTreeMap<TaskId, String> = RECOMMENDED.iter().map(|&(t, id)| (t, id.into())).collect();
    out.extend(chosen.iter().map(|(t, id)| (*t, id.clone())));
    out
}

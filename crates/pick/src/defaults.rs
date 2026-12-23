//! The model each task uses unless the user chose another (Default Models tab). Picked by measurement
//! and review; a task left out is picked automatically. A default not on this machine is skipped.

use std::collections::BTreeMap;

use aipro_contract::{Quality, TaskId};

/// Hy-MT2 30B-A3B: a translation model that kept its general skills. On the curation suite
/// (2026-10-24, English and Czech): translation 26 good · 4 slips · 0 wrong of 30 (best of six models),
/// exact summaries, clean spellcheck, labels 6/6 — at ~180 tok/s on one GPU.
const HY_MT2_30B: &str = "llama/Hy-MT2-30B-A3B-Q4_K_M";

/// Qwen3.8-Flash-Next: GPQA Diamond 91.7 — the best of the family, and it needs Strata's GPU + RAM
/// engine (aipro_runners::strata) to run at speed.
const QWEN38_FLASH_NEXT: &str = "llama/Qwen3.8-Flash-Next-UD-Q4_K_XL";

/// Muse Glimmer 1.5 (Meta, dense 30B, 1M context, always reasons): Meta's NVFP4 release on Basalt
/// (aipro_runners::basalt: ~40% faster prose and chat than the GGUF, 2-3x faster prompts), listed
/// only where Basalt runs (a Blackwell card, Basalt built). Ahead of Qwen4-35B-A3B on Meta's table
/// (AA index 34 vs 25, Terminal-Bench 34.9 vs 21.2, DeepSWE 74.1 vs 63.0) in a third of the output
/// tokens. The text and code default: switch it here, in one place.
pub const MUSE_GLIMMER: &str = "basalt/Muse-Glimmer-1.5-30B-NVFP4";

/// Where Basalt can't run: Unsloth's UD-Q4_K_XL from Meta's INT4 quantization-aware checkpoint,
/// on llama.cpp with its DFlash 2 drafter beside it.
pub const MUSE_GLIMMER_GGUF: &str = "llama/Muse-Glimmer-1.5-30B-UD-Q4_K_XL";

/// A default's stand-in where the default is not on this machine: (default, stand-in).
pub const FALLBACK: &[(&str, &str)] = &[(MUSE_GLIMMER, MUSE_GLIMMER_GGUF)];

/// `id`'s stand-in, if it has one.
pub fn fallback(id: &str) -> Option<&'static str> {
    FALLBACK.iter().find(|f| f.0 == id).map(|f| f.1)
}

/// `id` is the task's recommended model or that one's stand-in.
pub fn recommends(t: TaskId, id: &str) -> bool {
    recommended(t).is_some_and(|r| r == id || fallback(r) == Some(id))
}

/// Left out: picked by quality and language (speech.say — a voice per language; audio.music — one
/// engine).
pub const RECOMMENDED: &[(TaskId, &str)] = &[
    (TaskId::TextChat, MUSE_GLIMMER),
    // Translation stays with the model that won the translation suite. Labels too: Hy-MT2 got 6/6
    // small and fast, and Muse Glimmer reasons before every answer (no off switch).
    (TaskId::TextTranslate, HY_MT2_30B),
    (TaskId::TextClassify, HY_MT2_30B),
    (TaskId::TextCode, MUSE_GLIMMER),
    (TaskId::TextReason, MUSE_GLIMMER),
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
    (TaskId::ImageMesh, "media/trellis-2"),
    // Zero-shot: no training on the user's data; 120M, on the CPU.
    (TaskId::DataForecast, "forecast/chronos-2"),
];

/// The model each task uses at a quality — the profiles the Default Models tab shows. A task left out
/// is picked automatically (`pick`); the user's own choice for the task replaces every profile.
pub const TIERED: &[(TaskId, Quality, &str)] = &[
    // Coding and reasoning, fastest to best: Hy-MT2 keeps its general skills at ~180 tok/s on one GPU;
    // Muse Glimmer 1.5 is the default step up; Flash-Next (Strata: GPU + RAM) only
    // where "best" is asked.
    (TaskId::TextCode, Quality::Low, HY_MT2_30B),
    (TaskId::TextCode, Quality::Normal, MUSE_GLIMMER),
    (TaskId::TextCode, Quality::Best, QWEN38_FLASH_NEXT),
    (TaskId::TextReason, Quality::Low, HY_MT2_30B),
    (TaskId::TextReason, Quality::Normal, MUSE_GLIMMER),
    (TaskId::TextReason, Quality::Best, QWEN38_FLASH_NEXT),
    // 7/8 on the vision check, 0.5–1.2 s an image; Qwen3.8 27B: 5/8.
    (TaskId::VisionRead, Quality::Best, "llama/gemma-4-26B-A4B-it-UD-Q8_K_XL"),
];

/// A default for a fixed-shape job (translation, labels, pictures): short inputs, and it must fit
/// beside the others, so it keeps a short context. Every other text model may drive an agent and
/// gets the longest its engine holds.
pub fn keeps_small(id: &str) -> bool {
    let agent = |t: TaskId| matches!(t, TaskId::TextChat | TaskId::TextCode | TaskId::TextReason);
    let rows = RECOMMENDED.iter().copied().chain(TIERED.iter().map(|r| (r.0, r.2)));
    rows.into_iter().any(|(t, m)| !agent(t) && m == id)
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn muse_glimmer_is_the_text_default() {
        for t in [TaskId::TextChat, TaskId::TextCode, TaskId::TextReason] {
            assert_eq!(recommended(t), Some(MUSE_GLIMMER), "{t:?}");
            assert_eq!(tiered(t, Quality::Normal).unwrap_or(MUSE_GLIMMER), MUSE_GLIMMER, "{t:?}");
        }
        assert_eq!(recommended(TaskId::TextTranslate), Some(HY_MT2_30B));
        assert!(recommends(TaskId::TextCode, MUSE_GLIMMER_GGUF) && !recommends(TaskId::TextChat, HY_MT2_30B));
        assert!(keeps_small(HY_MT2_30B) && keeps_small("llama/gemma-3-12b-it-Q8_0"), "fixed-shape jobs");
        assert!(![MUSE_GLIMMER, MUSE_GLIMMER_GGUF, QWEN38_FLASH_NEXT, "llama/any"].into_iter().any(keeps_small));
    }
}

//! What each task an app asks for means — the one table that defines a task: the engine capability
//! that serves it, which of those models fit, what the input must hold, and how the UI names it.

use std::sync::LazyLock;

use aipro_contract::{Cap, Input, Task, TaskId};
use regex::Regex;

use crate::models::Model;

#[derive(Clone, Copy)]
pub struct TaskDef {
    pub cap: Cap,
    pub label: &'static str,
    /// "image → text", for the UI.
    pub out: &'static str,
    /// Which models of `cap` may serve it (None: all).
    pub fits: Option<fn(&Model) -> bool>,
    /// Serves models otherwise only asked for by id (lip-sync).
    pub by_name: bool,
    /// Only models that change a given image.
    pub edit: bool,
    /// What the input lacks, or None.
    pub input: Option<fn(&Input) -> Option<String>>,
}

const fn def(cap: Cap, label: &'static str, out: &'static str) -> TaskDef {
    TaskDef { cap, label, out, fits: None, by_name: false, edit: false, input: None }
}

fn talks(m: &Model) -> bool {
    m.audio_driven == Some(true)
}

static CLONES: LazyLock<Regex> = LazyLock::new(|| Regex::new("(?i)chatterbox|xtts").expect("a valid pattern"));

/// Voices that speak in the voice of a given recording.
pub fn clones(m: &Model) -> bool {
    CLONES.is_match(&m.name)
}

fn need(task: &str, shape: &str, ok: bool) -> Option<String> {
    (!ok).then(|| format!("\"{task}\" takes {shape}"))
}
fn has(x: &Option<String>) -> bool {
    x.as_deref().is_some_and(|s| !s.is_empty())
}

/// A task's definition.
pub fn task_def(t: TaskId) -> TaskDef {
    use TaskId::*;
    match t {
        TextChat => def(Cap::Text, "Text", "prompt → text"),
        TextTranslate => def(Cap::Translate, "Translate", "text → other language"),
        TextClassify => def(Cap::Classify, "Classify", "text → label"),
        TextCode => def(Cap::Text, "Coding", "task → code"),
        TextReason => def(Cap::Text, "Expert reasoning", "question → worked answer"),
        VisionRead => def(Cap::Vision, "Vision", "image → text"),
        ImageGenerate => def(Cap::Image, "Generate", "prompt → image"),
        ImageEdit => TaskDef {
            edit: true,
            input: Some(|i| need("image.edit", "{ image, prompt }", has(&i.image) && has(&i.prompt))),
            ..def(Cap::Image, "Edit", "image + prompt → image")
        },
        ImageColorize => TaskDef {
            fits: Some(|m| m.colorizes == Some(crate::models::Colorizes::Image)),
            input: Some(|i| need("image.colorize", "{ image }", has(&i.image))),
            ..def(Cap::Colorize, "Colorize", "b/w image → colour")
        },
        ImageUpscale => TaskDef {
            input: Some(|i| need("image.upscale", "{ image }", has(&i.image))),
            ..def(Cap::Upscale, "Upscale", "image → bigger, sharper")
        },
        ImageMesh => TaskDef {
            input: Some(|i| need("image.mesh", "{ image }", has(&i.image))),
            ..def(Cap::Mesh, "3D model", "image → 3D model")
        },
        VideoGenerate => TaskDef {
            fits: Some(|m| !talks(m)),
            input: Some(|i| need("video.generate", "{ prompt }", has(&i.prompt))),
            ..def(Cap::Video, "Generate", "prompt → video")
        },
        VideoAnimate => TaskDef {
            fits: Some(|m| !talks(m)),
            input: Some(|i| need("video.animate", "{ image, prompt }", has(&i.image) && has(&i.prompt))),
            ..def(Cap::Video, "Animate a picture", "image → video")
        },
        VideoTalk => TaskDef {
            fits: Some(talks),
            by_name: true,
            input: Some(|i| need("video.talk", "{ image, audio, prompt? }", has(&i.image) && has(&i.audio))),
            ..def(Cap::Video, "Talking head", "face + voice → video")
        },
        VideoColorize => TaskDef {
            fits: Some(|m| m.colorizes == Some(crate::models::Colorizes::Video)),
            input: Some(|i| need("video.colorize", "{ video }", has(&i.video))),
            ..def(Cap::Colorize, "Colorize", "b/w video → colour")
        },
        VideoUpscale => TaskDef {
            input: Some(|i| need("video.upscale", "{ video }", has(&i.video))),
            ..def(Cap::Upscale, "Upscale", "video → bigger, sharper")
        },
        VideoInterpolate => TaskDef {
            input: Some(|i| need("video.interpolate", "{ video }", has(&i.video))),
            ..def(Cap::Interpolate, "Smooth motion", "video → more frames")
        },
        SpeechTranscribe => def(Cap::Transcribe, "Transcribe", "audio → text"),
        SpeechSay => def(Cap::Speech, "Speak", "text → voice"),
        SpeechClone => TaskDef {
            fits: Some(clones),
            input: Some(|i| need("speech.clone", "{ text, voice: a recording }", has(&i.text) && has(&i.voice))),
            ..def(Cap::Speech, "Clone a voice", "text + sample → that voice")
        },
        SpeechConvert => TaskDef {
            input: Some(|i| need("speech.convert", "{ audio, voice: a recording }", has(&i.audio) && has(&i.voice))),
            ..def(Cap::Convert, "Change the voice", "recording + sample → that voice")
        },
        AudioMusic => def(Cap::Music, "Music", "prompt → music"),
        AudioEffects => def(Cap::Audio, "Sound effects", "prompt / video → sound"),
        DataForecast => TaskDef {
            input: Some(|i| {
                let ok = i.series.as_ref().is_some_and(|s| s.len() >= 3 && s.iter().all(|x| x.is_finite()));
                need("data.forecast", "{ series: [numbers, at least 3], horizon? }", ok)
            }),
            ..def(Cap::Forecast, "Forecast", "numbers over time → the next ones")
        },
    }
}

/// The task an older name stands for — its default and its UI row.
pub fn task_of(c: Cap) -> TaskId {
    match c {
        Cap::Text => TaskId::TextChat,
        Cap::Translate => TaskId::TextTranslate,
        Cap::Classify => TaskId::TextClassify,
        Cap::Vision => TaskId::VisionRead,
        Cap::Transcribe => TaskId::SpeechTranscribe,
        Cap::Image => TaskId::ImageGenerate,
        Cap::Video => TaskId::VideoGenerate,
        Cap::Speech => TaskId::SpeechSay,
        Cap::Audio => TaskId::AudioEffects,
        Cap::Music => TaskId::AudioMusic,
        Cap::Colorize => TaskId::VideoColorize,
        Cap::Upscale => TaskId::ImageUpscale,
        Cap::Interpolate => TaskId::VideoInterpolate,
        Cap::Mesh => TaskId::ImageMesh,
        Cap::Convert => TaskId::SpeechConvert,
        Cap::Forecast => TaskId::DataForecast,
    }
}

/// The task's wire name.
pub fn task_str(t: Task) -> &'static str {
    match t {
        Task::Id(id) => id.as_str(),
        Task::Cap(c) => c.as_str(),
    }
}

/// The task's id: itself, or the one an older name stands for.
pub fn task_id(t: Task) -> TaskId {
    match t {
        Task::Id(id) => id,
        Task::Cap(c) => task_of(c),
    }
}

/// What a task asks of a model. An older name: any model of its kind, as before — no narrowing, no
/// input check.
pub fn def_of(t: Task) -> TaskDef {
    match t {
        Task::Id(id) => task_def(id),
        Task::Cap(c) => def(c, task_def(task_of(c)).label, ""),
    }
}

/// Whether `m` can serve task `t`.
pub fn serves(m: &Model, t: Task) -> bool {
    let d = def_of(t);
    m.tasks.contains(&d.cap) && d.fits.is_none_or(|f| f(m)) && (!d.edit || m.edits == Some(true))
}

/// A model's capabilities, as the Models tab tags them.
pub fn cap_label(c: Cap) -> &'static str {
    match c {
        Cap::Text => "Text",
        Cap::Translate => "Translate",
        Cap::Classify => "Classify",
        Cap::Vision => "Vision",
        Cap::Transcribe => "Transcribe",
        Cap::Image => "Image",
        Cap::Video => "Video",
        Cap::Speech => "Speech",
        Cap::Audio => "Sound",
        Cap::Music => "Music",
        Cap::Colorize => "Colorize",
        Cap::Upscale => "Upscale",
        Cap::Interpolate => "Interpolate",
        Cap::Mesh => "3D model",
        Cap::Convert => "Voice change",
        Cap::Forecast => "Forecast",
    }
}

/// The groups tasks show under, in UI order: (group, label).
pub const GROUPS: &[(&str, &str)] = &[
    ("text", "Text"),
    ("vision", "Vision"),
    ("image", "Image"),
    ("video", "Video"),
    ("speech", "Speech"),
    ("audio", "Audio"),
    ("data", "Data"),
];

/// The group a task shows under: "text.code" → "text".
pub fn group_of(t: TaskId) -> &'static str {
    t.as_str().split('.').next().unwrap_or("")
}

/// "Text · Coding" — a task as the UI names it (an older name: its task's).
pub fn task_name(t: Task) -> String {
    let id = task_id(t);
    let group = GROUPS.iter().find(|g| g.0 == group_of(id)).map_or("", |g| g.1);
    format!("{group} · {}", task_def(id).label)
}

/// What a task takes and gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TaskIo {
    pub takes: &'static str,
    pub gives: &'static str,
}

/// What each task takes and gives — for apps (`capabilities()`) and the docs (`aipro --help`): one
/// source.
pub fn task_io(t: TaskId) -> TaskIo {
    use TaskId::*;
    let (takes, gives) = match t {
        TextChat => ("{ messages } or { text } — write · fix · reply · summarize · extract", "value: string"),
        TextTranslate => ("{ text, to, from? }", "value: string"),
        TextClassify => ("{ text, labels }", "value: { label | null, raw }"),
        TextCode => ("{ messages } (agentic coding)", "value: string · with params.tools: { text, tool_calls }"),
        TextReason => ("{ messages } (expert questions)", "value: string"),
        VisionRead => ("{ messages } (images: file paths) or { text, image }", "value: string"),
        ImageGenerate => ("{ prompt, negative? }", "files: one PNG; meta: { seed, width, height, asked?, notice? }"),
        ImageEdit => ("{ image, prompt, negative? }", "files: one PNG"),
        ImageColorize => ("{ image } (black and white)", "files: one PNG"),
        ImageUpscale => ("{ image } (params.scale: 1–4, default 2)", "files: one PNG; meta: { width, height, scale }"),
        ImageMesh => (
            "{ image } (one thing, whole, on a plain background; params.faces: 5000–500000, default 200000; params.texture: 1024 · 2048 · 4096, default 2048)",
            "files: one GLB (y up, colour, roughness and normal maps); meta: { seed, faces, texture }",
        ),
        VideoGenerate => {
            ("{ prompt, negative? }", "files: one MP4; meta: { seed, width, height, asked?, frames, fps, secs, sound }")
        }
        VideoAnimate => ("{ image, prompt, negative? } (image: the first frame)", "files: one MP4"),
        VideoTalk => ("{ image, audio, prompt? } (image: the face; audio: the spoken line)", "files: one MP4"),
        VideoColorize => ("{ video } (black and white; its sound is kept)", "files: one MP4; meta: { pipeline, secs }"),
        VideoUpscale => (
            "{ video } (params.scale: 1–4, default 2; its sound is kept)",
            "files: one MP4; meta: { width, height, scale, frames, fps }",
        ),
        VideoInterpolate => (
            "{ video } (params.multiplier: 2–8 frames per frame, default 2; its sound is kept)",
            "files: one MP4; meta: { frames, fps }",
        ),
        SpeechTranscribe => (
            "{ audio, lang? } (any format ffmpeg reads)",
            "value: { text, lang, segments: [{ start, end, text, words: [{ word, start, end, p }] }] } (seconds; p: confidence 0..1; translate: true → text in English, words as spoken)",
        ),
        SpeechSay => ("{ text, lang, voice? } (voice: a voice name)", "files: one WAV; meta: { secs, voice, lang }"),
        SpeechClone => ("{ text, lang, voice } (voice: a short recording)", "files: one WAV"),
        SpeechConvert => (
            "{ audio, voice } (audio: what is said, any language; voice: a short recording of the new voice)",
            "files: one WAV; meta: { secs }",
        ),
        AudioMusic => ("{ prompt, lyrics? }", "files: [{ path, mime, blob, meta }]"),
        AudioEffects => ("{ prompt, negative?, video? } (video: score this clip)", "files: one WAV; meta: { secs }"),
        DataForecast => (
            "{ series, horizon? } (series: past values, oldest first, evenly spaced; horizon: how many next, default 12)",
            "value: { forecast, low, high } (each horizon numbers: median, 10% and 90% quantiles)",
        ),
    };
    TaskIo { takes, gives }
}

//! The media engine's models as aipro entries: images, video, lip-sync, soundtracks, voices. The facts
//! are `media_catalog`; this maps each to what aipro picks, downloads and lists by. Data. Pure.

use std::sync::LazyLock;

use aipro_contract::{Cap, Input, ModelRole, Quality};

use crate::catalog::{Engine, Entry, MediaSpec, Snap};
use crate::media_catalog::{ALL_MODELS, CatalogEntry, KOKORO_MODEL, Tier, VOICES, makes_own_sound};

/// MMS names its languages in three letters; aipro speaks in two.
const ISO1: &[(&str, &str)] = &[
    ("deu", "de"),
    ("pol", "pl"),
    ("ukr", "uk"),
    ("rus", "ru"),
    ("spa", "es"),
    ("fra", "fr"),
    ("por", "pt"),
    ("nld", "nl"),
    ("tur", "tr"),
    ("hun", "hu"),
    ("ron", "ro"),
    ("ell", "el"),
    ("swe", "sv"),
    ("fin", "fi"),
    ("bul", "bg"),
    ("lav", "lv"),
    ("ara", "ar"),
    ("hin", "hi"),
    ("ind", "id"),
    ("vie", "vi"),
    ("tha", "th"),
    ("kor", "ko"),
    ("heb", "he"),
    ("fas", "fa"),
    ("ben", "bn"),
    ("tam", "ta"),
    ("swh", "sw"),
];

fn lang(code: &str) -> &str {
    ISO1.iter().find(|x| x.0 == code).map_or_else(|| code.split('-').next().unwrap_or(code), |x| x.1)
}

fn task(role: ModelRole) -> Cap {
    match role {
        ModelRole::Image => Cap::Image,
        ModelRole::Video | ModelRole::Talk => Cap::Video,
        ModelRole::Ambience => Cap::Audio,
        ModelRole::Voice => Cap::Speech,
        ModelRole::Upscale => Cap::Upscale,
        ModelRole::Interpolate => Cap::Interpolate,
        ModelRole::Mesh => Cap::Mesh,
    }
}

/// Voices that also change the voice of a recording (speech.convert).
const CONVERTS: &[&str] = &["chatterbox-mtl"];

/// Image models that also change a given picture.
const EDITS: &[&str] = &["qwen-image-21"];

/// Served only when an app names them: an adult-tuned model, a voice for non-commercial use only, and
/// lip-sync (it needs a spoken line — not what a plain "video" means).
const BY_NAME: &[&str] = &["kroma", "xtts-v2"];

/// Voices by quality: the most natural, the many-language one, one small voice per language.
fn voice_tier(pipeline: &str) -> Quality {
    match pipeline {
        "Chatterbox" => Quality::Best,
        "VitsModel" => Quality::Low,
        _ => Quality::Normal,
    }
}

/// A role-less model is a companion (a base, an encoder, a support pack): listed nowhere, fetched with
/// the model that needs it.
fn entry_of(m: &CatalogEntry) -> Entry {
    let s = &m.spec;
    let id = s.id.as_str();
    let tasks = s.role.map_or(vec![], |r| {
        let convert = CONVERTS.contains(&id).then_some(Cap::Convert);
        std::iter::once(task(r)).chain(convert).collect()
    });
    let langs = (s.role == Some(ModelRole::Voice)).then(|| {
        let mut out: Vec<String> = vec![];
        for v in VOICES.iter().filter(|v| v.model == id) {
            let l = lang(&v.code);
            if !out.iter().any(|x| x == l) {
                out.push(l.into());
            }
        }
        out
    });
    let yes = |b: bool| b.then_some(true);
    Entry {
        id: id.into(),
        engine: Engine::Media,
        tasks,
        repo: s.repo.clone(),
        file: String::new(), // a folder; complete when its marker is there
        size_b: s.size_bytes,
        params: s.params.clone(),
        quant: s.precision.as_str().to_uppercase(),
        family: if s.pipeline.is_empty() { id.into() } else { s.pipeline.clone() },
        url: None,
        also: None,
        langs,
        by: None,
        snaps: Some(vec![Snap {
            repo: s.repo.clone(),
            revision: Some(s.revision.clone()),
            include: None,
            deny: Some(m.deny.clone()),
            deny_exact: m.deny_exact.clone(),
            only: m.only.clone(),
            keep: m.keep.clone(),
        }]),
        needs: s.companions.clone().filter(|c| !c.is_empty()),
        media: Some(MediaSpec {
            spec: m.clone(),
            tier: m.tier.map_or_else(
                || voice_tier(&s.pipeline),
                |t| match t {
                    Tier::BestQuality => Quality::Best,
                    Tier::Balanced => Quality::Normal,
                    Tier::Fastest => Quality::Low,
                },
            ),
            need_b: (s.vram_gb * 1e9).round() as u64,
            license: Some(s.license.clone()),
            edits: yes(EDITS.contains(&id)),
            sound: yes(makes_own_sound(s)),
            by_name: yes(BY_NAME.contains(&id) || s.role == Some(ModelRole::Talk)),
        }),
    }
}

/// Every media model as an entry — but Kokoro: aipro's speech engine runs it (on the CPU, already
/// there), so the media engine does not load a second copy.
pub static MEDIA: LazyLock<Vec<Entry>> =
    LazyLock::new(|| ALL_MODELS.iter().filter(|m| m.spec.id != KOKORO_MODEL.id).map(entry_of).collect());

/// Per-request params each media task takes; `None`: not a media task.
pub fn media_params(task: Cap) -> Option<&'static [&'static str]> {
    Some(match task {
        Cap::Image => &["seed", "steps", "guidance", "width", "height", "sampler", "clipSkip", "quant", "loras"],
        Cap::Video => &[
            "seed",
            "steps",
            "guidance",
            "width",
            "height",
            "seconds",
            "quant",
            "loras",
            "sound",
            "soundPrompt",
            "soundNegative",
            "soundGuidance",
            "soundModality",
            "gemma",
        ],
        Cap::Audio => &["seed", "steps", "guidance", "seconds"],
        Cap::Speech => &["speed"],
        Cap::Upscale => &["seed", "scale"],
        Cap::Interpolate => &["multiplier"],
        Cap::Mesh => &["seed", "faces", "texture"],
        Cap::Convert => &[],
        _ => return None,
    })
}

/// JS truthiness of an optional string: present and not empty.
pub fn given(x: &Option<String>) -> bool {
    x.as_deref().is_some_and(|s| !s.is_empty())
}

/// What a media task lacks in `input`, or `None` when it has enough to run. `edits`: the model changes a
/// given picture; `talks`: it makes a face speak.
pub fn media_input(task: Cap, i: &Input, edits: bool, talks: bool) -> Option<String> {
    let bad = |ok: bool, msg: &str| (!ok).then(|| msg.to_string());
    match task {
        Cap::Upscale => bad(given(&i.image) || given(&i.video), r#""upscale" takes { image } or { video }"#),
        Cap::Interpolate => bad(given(&i.video), r#""interpolate" takes { video }"#),
        Cap::Mesh => bad(given(&i.image), r#""mesh" takes { image }"#),
        Cap::Convert => bad(given(&i.audio) && given(&i.voice), r#""convert" takes { audio, voice: a recording }"#),
        Cap::Speech => bad(given(&i.text), r#""speech" takes { text, lang?, voice? }"#),
        Cap::Audio => bad(given(&i.prompt) || given(&i.video), r#""audio" takes { prompt, video?, negative? }"#),
        Cap::Video if talks => bad(
            given(&i.image) && given(&i.audio),
            r#"this model makes a face speak: "video" takes { image, audio, prompt? } — audio: the spoken line"#,
        ),
        _ if !given(&i.prompt) => Some(if task == Cap::Video {
            r#""video" takes { prompt, image?, negative? } — image: the first frame"#.into()
        } else {
            r#""image" takes { prompt, image?, negative? } — image: the picture to change"#.into()
        }),
        Cap::Image if given(&i.image) && !edits => {
            Some("this model makes new images only — ask with edit: true for one that changes a picture".into())
        }
        _ => None,
    }
}

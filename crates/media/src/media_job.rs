//! An app's request → the media engine's job (engine.py's ops): the model's defaults filled in, the size
//! it really renders, a long clip as passes, every file by path. Pure: where models are on disk comes in
//! as [`Where::dir_of`], randomness as [`seed_of`]'s `rnd`.

use std::collections::BTreeMap;

use aipro_contract::js::num;
use aipro_contract::{Backend, Input, ModelKind, ModelRole};
use serde::Serialize;
use serde_json::Value;

use crate::catalog::Entry;
use crate::media::given;
use crate::media_catalog::{CatalogEntry, VOICES, comfy_parts, makes_own_sound, model_by_id};
use crate::media_plan::{FramePlan, Shape, Size, frame_plan, model_size, native_size};

/// A request's `params`, as the app sent them.
pub type Params = BTreeMap<String, Value>;

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Lora {
    pub path: String,
    #[serde(serialize_with = "num")]
    pub strength: f64,
}

/// ComfyUI's folders.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct ComfyDirs {
    pub dir: String,
    pub work: String,
}

/// Where things are: each catalog model's folder, ComfyUI, the job's output file.
pub struct Where<'a> {
    pub dir_of: &'a dyn Fn(&str) -> String,
    pub out: String,
    pub comfy: Option<ComfyDirs>,
    pub lora_path: &'a dyn Fn(&str) -> String,
    /// Steps a distillation LoRA among these runs at, or 0.
    pub lora_steps: &'a dyn Fn(&[String]) -> u64,
}

/// A number the app gave, else `d`.
fn num_or(v: Option<&Value>, d: f64) -> f64 {
    v.and_then(Value::as_f64).unwrap_or(d)
}

/// A string the app gave, else "".
fn str_of(v: Option<&Value>) -> String {
    v.and_then(Value::as_str).unwrap_or_default().into()
}

fn spec_of(e: &Entry) -> &CatalogEntry {
    &e.media.as_ref().expect("a media entry").spec
}

/// The app's seed, else a fresh one from `rnd` (0..1) — returned, so the result can be repeated.
pub fn seed_of(p: &Params, rnd: impl FnOnce() -> f64) -> i64 {
    match p.get("seed").and_then(Value::as_f64) {
        Some(s) => s.trunc() as i64,
        None => (rnd() * 2f64.powi(31)).floor() as i64,
    }
}

/// `quant`: auto (the engine decides; sent as "") · fp8 · fp8w (weights only) · nf4 (4-bit).
fn quant_of(p: &Params) -> Result<String, String> {
    let q = str_of(p.get("quant"));
    if !q.is_empty() && !["auto", "fp8", "fp8w", "nf4"].contains(&q.as_str()) {
        return Err(format!(r#"quant is one of auto, fp8, fp8w, nf4 — not "{q}""#));
    }
    Ok(if q == "auto" { String::new() } else { q })
}

/// `loras`: `[{ name, strength? }]` — a file in aipro's LoRA folder.
fn loras_of(p: &Params, w: &Where) -> Result<Vec<Lora>, String> {
    let Some(v) = p.get("loras") else { return Ok(vec![]) };
    let Some(ls) = v.as_array() else { return Err("loras is [{ name, strength? }]".into()) };
    ls.iter()
        .map(|l| {
            let name = str_of(l.get("name"));
            if name.is_empty() || name.contains('/') || name.contains('\\') {
                return Err(format!(r#"loras: "{name}" is not a LoRA name (see loras())"#));
            }
            Ok(Lora { path: (w.lora_path)(&name), strength: num_or(l.get("strength"), 1.0) })
        })
        .collect()
}

fn lora_names(p: &Params) -> Vec<String> {
    p.get("loras").and_then(Value::as_array).map_or(vec![], |ls| ls.iter().map(|l| str_of(l.get("name"))).collect())
}

/// Steps and guidance: the app's; else a distillation LoRA's (its steps, no CFG — it was trained
/// without); else the model's.
fn sampling(spec: &CatalogEntry, p: &Params, w: &Where) -> (f64, f64) {
    let distil = (w.lora_steps)(&lora_names(p));
    let steps = num_or(p.get("steps"), if distil > 0 { distil } else { spec.spec.steps } as f64);
    let guidance = num_or(p.get("guidance"), if distil > 0 { 1.0 } else { spec.spec.guidance });
    (steps, guidance)
}

/// The size a request renders at: `width`×`height` drawn natively, `asked` the size wanted (larger when
/// `upscale`: the app enlarges on the way out).
#[derive(Serialize, Clone, Copy, Debug, PartialEq)]
pub struct RenderSize {
    pub width: u64,
    pub height: u64,
    pub asked: Size,
    pub upscale: bool,
}

/// The size an app asked for (else the given image's, else the model's own in `dflt`'s shape), and what
/// the model renders for it.
pub fn size_of(spec: &CatalogEntry, p: &Params, dflt: Shape, image: Option<Size>) -> Result<RenderSize, String> {
    let shape = match image {
        Some(i) if i.width >= i.height => Shape::Landscape,
        Some(_) => Shape::Portrait,
        None => dflt,
    };
    let (w, h) = match (p.get("width").and_then(Value::as_f64), p.get("height").and_then(Value::as_f64)) {
        (Some(w), Some(h)) => (w.trunc() + 0.0, h.trunc() + 0.0),
        _ => {
            let s = image.unwrap_or_else(|| model_size(&spec.spec, shape));
            (s.width as f64, s.height as f64)
        }
    };
    if w < 16.0 || h < 16.0 || w * h > 64e6 {
        return Err(format!("width × height {w}×{h} is out of range"));
    }
    let asked = Size { width: w as u64, height: h as u64 };
    let (n, upscale) = native_size(asked, &spec.spec);
    Ok(RenderSize { width: n.width, height: n.height, asked, upscale })
}

/// ComfyUI's files by role, and its server's folders.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Comfy {
    #[serde(flatten)]
    pub dirs: ComfyDirs,
    pub files: BTreeMap<String, String>,
}

fn comfy_of(spec: &CatalogEntry, w: &Where) -> Result<Option<Comfy>, String> {
    if spec.spec.backend != Some(Backend::Comfy) {
        return Ok(None);
    }
    let dirs = w.comfy.clone().ok_or("ComfyUI is not set up")?;
    let files = comfy_parts(spec)?
        .into_iter()
        .map(|(role, x)| (role, format!("{}/{}", (w.dir_of)(&x.model.spec.id), x.file)))
        .collect();
    Ok(Some(Comfy { dirs, files }))
}

#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ImageJob {
    pub op: &'static str,
    pub model: CatalogEntry,
    pub path: String,
    pub prompt: String,
    pub negative: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    pub width: u64,
    pub height: u64,
    pub target_width: u64,
    pub target_height: u64,
    #[serde(serialize_with = "num")]
    pub steps: f64,
    #[serde(serialize_with = "num")]
    pub guidance: f64,
    pub sampler: String,
    #[serde(serialize_with = "num")]
    pub clip_skip: f64,
    pub seed: i64,
    pub quant_mode: String,
    pub loras: Vec<Lora>,
    pub out: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub comfy: Option<Comfy>,
}

/// A still: `image` is the given picture's size, when there is one.
pub fn image_job(
    e: &Entry,
    input: &Input,
    p: &Params,
    seed: i64,
    w: &Where,
    image: Option<Size>,
) -> Result<(ImageJob, RenderSize), String> {
    let spec = spec_of(e);
    let size = size_of(spec, p, Shape::Square, image)?;
    let (steps, guidance) = sampling(spec, p, w);
    let sampler = str_of(p.get("sampler"));
    let job = ImageJob {
        op: "image",
        model: spec.clone(),
        path: (w.dir_of)(&e.id),
        prompt: input.prompt.clone().unwrap_or_default(),
        negative: input.negative.clone().unwrap_or_default(),
        image: input.image.clone().filter(|s| !s.is_empty()),
        width: size.width,
        height: size.height,
        target_width: size.width,
        target_height: size.height,
        steps,
        guidance,
        sampler: if sampler.is_empty() { "default".into() } else { sampler },
        clip_skip: num_or(p.get("clipSkip"), -1.0),
        seed,
        quant_mode: quant_of(p)?,
        loras: loras_of(p, w)?,
        out: w.out.clone(),
        comfy: comfy_of(spec, w)?,
    };
    Ok((job, size))
}

/// The video model as the engine reads it: its facts, and where its parts are.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct VideoModel {
    #[serde(flatten)]
    pub spec: CatalogEntry,
    pub support_path: String,
    pub gemma_path: String,
}

#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct VideoJob {
    pub op: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub comfy: Option<Comfy>,
    pub model: VideoModel,
    pub path: String,
    pub base_path: String,
    pub audio_encoder_path: String,
    pub support_path: String,
    pub prompt: String,
    pub negative: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    pub width: u64,
    pub height: u64,
    pub target_width: u64,
    pub target_height: u64,
    pub fps: u64,
    pub segments: u64,
    pub frames_per_segment: u64,
    #[serde(serialize_with = "num")]
    pub steps: f64,
    #[serde(serialize_with = "num")]
    pub guidance: f64,
    pub seed: i64,
    pub loras: Vec<Lora>,
    /// The model's own soundtrack (LTX-2); every other sound is a separate "audio" request the app mixes.
    pub audio: bool,
    pub audio_prompt: String,
    pub audio_negative: String,
    #[serde(serialize_with = "num")]
    pub audio_guidance: f64,
    #[serde(serialize_with = "num")]
    pub audio_modality: f64,
    /// Lip-sync: the spoken line drives the mouth, and is the clip's sound ("" for other models).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speech_path: Option<String>,
    pub quant_mode: String,
    pub out: String,
}

/// A clip from a first frame (`image`: its size).
pub fn video_job(
    e: &Entry,
    input: &Input,
    p: &Params,
    seed: i64,
    w: &Where,
    image: Size,
) -> Result<(VideoJob, RenderSize, FramePlan), String> {
    let spec = spec_of(e);
    let size = size_of(spec, p, Shape::Landscape, Some(image))?;
    let plan = frame_plan(num_or(p.get("seconds"), 5.0), &spec.spec);
    let companions: Vec<&CatalogEntry> = spec.spec.companions.iter().flatten().map(|id| model_by_id(id)).collect();
    let dir = |m: Option<&&CatalogEntry>| m.map_or(String::new(), |m| (w.dir_of)(&m.spec.id));
    let support = dir(companions.iter().find(|m| m.spec.id == "ltx2-support"));
    let sound = makes_own_sound(&spec.spec) && p.get("sound") != Some(&Value::Bool(false));
    let comfy = comfy_of(spec, w)?;
    let mut model = spec.clone();
    if let Some(f) = &spec.spec.single_file_name {
        model.spec.single_file = Some(format!("{}/{f}", (w.dir_of)(&e.id)));
    }
    let (steps, guidance) = sampling(spec, p, w);
    let loras = loras_of(p, w)?;
    let job = VideoJob {
        op: "video",
        comfy,
        model: VideoModel { spec: model, support_path: support.clone(), gemma_path: str_of(p.get("gemma")) },
        path: (w.dir_of)(&e.id),
        base_path: dir(companions.iter().find(|m| m.spec.kind == ModelKind::I2v)),
        audio_encoder_path: dir(companions.iter().find(|m| m.spec.kind == ModelKind::Speech)),
        support_path: support,
        prompt: input.prompt.clone().unwrap_or_default(),
        negative: input.negative.clone().unwrap_or_default(),
        image: input.image.clone(),
        width: size.width,
        height: size.height,
        target_width: size.width,
        target_height: size.height,
        fps: plan.fps,
        segments: plan.segments,
        frames_per_segment: plan.frames_per_segment,
        steps,
        guidance,
        seed,
        loras,
        audio: sound,
        audio_prompt: str_of(p.get("soundPrompt")),
        audio_negative: str_of(p.get("soundNegative")),
        audio_guidance: num_or(p.get("soundGuidance"), 0.0),
        audio_modality: num_or(p.get("soundModality"), 0.0),
        speech_path: if spec.spec.audio_driven == Some(true) { input.audio.clone() } else { Some(String::new()) },
        quant_mode: quant_of(p)?,
        out: w.out.clone(),
    };
    Ok((job, size, plan))
}

/// The soundtrack model with its folder and its parts' (by id).
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct AudioModel {
    #[serde(flatten)]
    pub spec: CatalogEntry,
    pub path: String,
    pub parts: BTreeMap<String, String>,
}

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct AudioJob {
    pub op: &'static str,
    pub model: AudioModel,
    pub prompt: String,
    pub negative: String,
    pub video: String,
    #[serde(serialize_with = "num")]
    pub seconds: f64,
    pub out: String,
}

pub fn audio_job(e: &Entry, input: &Input, p: &Params, w: &Where) -> AudioJob {
    let spec = spec_of(e);
    let parts = spec.spec.companions.iter().flatten().map(|id| (id.clone(), (w.dir_of)(id))).collect();
    AudioJob {
        op: "audio",
        model: AudioModel { spec: spec.clone(), path: (w.dir_of)(&e.id), parts },
        prompt: input.prompt.clone().unwrap_or_default(),
        negative: input.negative.clone().unwrap_or_default(),
        video: input.video.clone().unwrap_or_default(),
        seconds: num_or(p.get("seconds"), 8.0),
        out: w.out.clone(),
    }
}

/// A voice model as the engine reads it: which engine, the voice it uses, the language code it expects.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct SpeechModel {
    #[serde(flatten)]
    pub spec: CatalogEntry,
    pub path: String,
    /// xtts · chatterbox · mms
    pub engine: &'static str,
    /// A speaker, or a recording to imitate.
    pub handle: String,
    pub code: String,
}

#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SpeechJob {
    pub op: &'static str,
    pub text: String,
    pub voice: String,
    #[serde(serialize_with = "num")]
    pub rate: f64,
    pub out: String,
    pub speech_model: SpeechModel,
}

/// How a media voice speaks. `input.voice`: a voice id from [`VOICES`], a speaker name, or a recording
/// (a local file: `is_file`).
pub fn speech_job(e: &Entry, input: &Input, p: &Params, w: &Where, is_file: bool) -> SpeechJob {
    let spec = spec_of(e);
    let id = spec.spec.id.as_str();
    let voice = input.voice.clone().unwrap_or_default();
    let known = VOICES.iter().find(|v| v.id == voice && v.model == id);
    let lang = input.lang.clone().unwrap_or_else(|| known.map_or("en".into(), |v| v.code.clone()));
    let engine = match spec.spec.pipeline.as_str() {
        "Xtts" => "xtts",
        "Chatterbox" => "chatterbox",
        _ => "mms",
    };
    let mms = id.get(4..).unwrap_or_default();
    let handle = match known {
        _ if is_file => voice.clone(),
        Some(v) => v.handle.clone(),
        None if engine == "mms" => mms.into(),
        None => voice.clone(),
    };
    let code = match engine {
        "mms" => mms.into(),
        // XTTS wants "zh-cn" for Chinese; the others take aipro's codes.
        "xtts" if lang == "zh" => "zh-cn".into(),
        _ => lang,
    };
    SpeechJob {
        op: "speech",
        text: input.text.clone().unwrap_or_default(),
        voice,
        rate: num_or(p.get("speed"), 1.0),
        out: w.out.clone(),
        speech_model: SpeechModel { spec: spec.clone(), path: (w.dir_of)(&e.id), engine, handle, code },
    }
}

#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ToolJob {
    /// upscale · interpolate · mesh
    pub op: &'static str,
    pub source: String,
    pub video: bool,
    #[serde(serialize_with = "num")]
    pub scale: f64,
    pub multiplier: u64,
    /// A 3D model's triangles, and the side of its textures in pixels.
    pub faces: u64,
    pub texture: u64,
    pub max_pixels: u64,
    pub seed: i64,
    pub out: String,
    pub model: CatalogEntry,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub comfy: Option<Comfy>,
}

/// An upscale, a frame interpolation or a 3D model (ComfyUI): the file in, the result out. `scale` 1–4 (the engine
/// lowers it to keep the result within 4K); `multiplier` 2–8; `faces` 5 000–500 000;
/// `texture` 1024, 2048 or 4096: the next one up.
pub fn tool_job(e: &Entry, input: &Input, p: &Params, seed: i64, w: &Where) -> Result<ToolJob, String> {
    let spec = spec_of(e);
    let clamp = |v: f64, lo: f64, hi: f64| hi.min(lo.max(v));
    Ok(ToolJob {
        op: match spec.spec.role {
            Some(ModelRole::Interpolate) => "interpolate",
            Some(ModelRole::Mesh) => "mesh",
            _ => "upscale",
        },
        source: input.video.clone().or_else(|| input.image.clone()).unwrap_or_default(),
        video: given(&input.video),
        scale: clamp(num_or(p.get("scale"), 2.0), 1.0, 4.0),
        multiplier: clamp(num_or(p.get("multiplier"), 2.0), 2.0, 8.0).round() as u64,
        faces: clamp(num_or(p.get("faces"), 200_000.0), 5_000.0, 500_000.0).round() as u64,
        texture: (clamp(num_or(p.get("texture"), 2048.0), 1024.0, 4096.0) as u64).next_power_of_two(),
        max_pixels: spec.spec.max_pixels,
        seed,
        out: w.out.clone(),
        model: spec.clone(),
        comfy: comfy_of(spec, w)?,
    })
}

/// A voice model and its folder.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct ModelAt {
    #[serde(flatten)]
    pub spec: CatalogEntry,
    pub path: String,
}

#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ConvertJob {
    pub op: &'static str,
    pub audio: String,
    pub voice: String,
    pub out: String,
    pub speech_model: ModelAt,
}

/// A recording spoken again in another voice (Chatterbox's converter).
pub fn convert_job(e: &Entry, input: &Input, w: &Where) -> ConvertJob {
    ConvertJob {
        op: "convert",
        audio: input.audio.clone().unwrap_or_default(),
        voice: input.voice.clone().unwrap_or_default(),
        out: w.out.clone(),
        speech_model: ModelAt { spec: spec_of(e).clone(), path: (w.dir_of)(&e.id) },
    }
}

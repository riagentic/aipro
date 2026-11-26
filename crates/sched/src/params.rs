//! Per-request settings an app may send: only what works on an already-loaded model (seed,
//! temperature, steps…). Load-time settings (context size, GPU layers, quantization, offload) are
//! aipro's — they would force a reload.

use serde_json::Value;
use std::collections::BTreeMap;

/// OpenAI-compatible text / vision.
pub const TEXT_PARAMS: &[&str] = &[
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "max_tokens",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "repeat_penalty",
    "response_format",
    "reasoning_effort",
    "logit_bias",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
];

/// bw2col colorize. `ddcolor_model`: artistic (images' default) · large (videos') · modelscope ·
/// tiny. `quality`: draft · normal · best (videos). `input_size`: 512, or 1024 for small objects
/// (~4× slower).
pub const COLORIZE_PARAMS: &[&str] = &["ddcolor_model", "quality", "input_size"];

/// ACE-Step music.
pub const MUSIC_PARAMS: &[&str] = &[
    "audio_duration",
    "inference_steps",
    "guidance_scale",
    "seed",
    "use_random_seed",
    "bpm",
    "key_scale",
    "time_signature",
    "vocal_language",
    "thinking",
    "batch_size",
    "shift",
    "use_adg",
];

/// whisper.cpp transcription. `translate`: into English. `prompt`: words and spelling to expect
/// (names, jargon).
pub const TRANSCRIBE_PARAMS: &[&str] = &["temperature", "translate", "prompt"];

/// Speech synthesis.
pub const SPEECH_PARAMS: &[&str] = &["speed"];

/// `None` = all allowed; else why the request is refused (unknown keys in sorted order).
pub fn check_params(allowed: &[&str], params: &BTreeMap<String, Value>) -> Option<String> {
    let bad: Vec<&str> = params.keys().map(String::as_str).filter(|k| !allowed.contains(k)).collect();
    (!bad.is_empty()).then(|| {
        format!(
            "params {} not accepted — aipro manages how models load. Per-request params here: {}",
            bad.join(", "),
            allowed.join(", ")
        )
    })
}

//! A failure in words the user can act on, the engine's own line after it (for a bug report).
//! Never only a raw log line.

use regex::{Captures, Regex};
use std::sync::LazyLock;

type Say = fn(&Captures) -> String;

static CAUSES: LazyLock<Vec<(Regex, Say)>> = LazyLock::new(|| {
    let causes: [(&str, Say); 8] = [
        (r"(?i)unknown model architecture:?\s*'?([0-9A-Za-z_.-]+)", |m| {
            format!("this llama.cpp build cannot run \"{}\" models yet — a newer build can", &m[1])
        }),
        (r"(?i)out of memory|cudaMalloc failed|failed to allocate|CUDA_ERROR_OUT_OF_MEMORY", |_| {
            "ran out of GPU memory".into()
        }),
        (r"(?i)no CUDA-capable device|CUDA driver version is insufficient", |_| {
            "the GPU driver is missing or too old for this engine".into()
        }),
        (r"(?i)No such file|ENOENT", |_| "a file it needs is missing".into()),
        (r"(?i)address already in use", |_| "its port is taken by another program".into()),
        (r"(?i)connection refused|ECONNREFUSED|error sending request", |_| {
            "the engine stopped answering (it may have crashed)".into()
        }),
        (r"(?i)killed|signal 9|SIGKILL", |_| "the engine was killed — the system may have run out of RAM".into()),
        (r"(?i)error loading model|failed to load model|invalid magic|gguf", |_| {
            "the model file could not be read — damaged, or a format this build does not know".into()
        }),
    ];
    causes.into_iter().map(|(re, say)| (Regex::new(re).expect("a valid pattern"), say)).collect()
});

/// "ran out of GPU memory — <the engine's line>"; unknown: the line as is.
pub fn plain(raw: &str) -> String {
    let line = raw.trim();
    for (re, say) in CAUSES.iter() {
        if let Some(m) = re.captures(line) {
            let cause = say(&m);
            if line.to_lowercase().starts_with(&cause.to_lowercase()) {
                return line.into();
            }
            let cut = line.char_indices().nth(200).map_or(line.len(), |(i, _)| i);
            return format!("{cause} — {}", &line[..cut]);
        }
    }
    line.into()
}

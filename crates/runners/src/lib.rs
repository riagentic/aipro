//! aipro's pure hardware and model-runner rules: the VRAM reserve policy,
//! GGUF headers, llama.cpp placement, Strata, Basalt and FITQ, the CPU reserve,
//! request speed. No I/O: facts in, decisions out.

pub mod basalt;
pub mod cpu;
pub mod fitq;
pub mod gguf;
pub mod hw;
pub mod llama_plan;
pub mod speed;
pub mod strata;

/// JavaScript's `Math.round`: halves toward +∞.
pub(crate) fn js_round(x: f64) -> f64 {
    let f = x.floor();
    if x - f >= 0.5 { f + 1.0 } else { f }
}

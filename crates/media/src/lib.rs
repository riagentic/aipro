//! aipro's media rules: the model catalogue, what each model renders, the engine's jobs, checkpoint
//! and LoRA fingerprints, image sniffing, colorize progress. Pure: no I/O, clocks, env or randomness.

pub mod catalog;
pub mod checkpoint;
pub mod colorize;
pub mod imagemeta;
pub mod lora;
pub mod media;
pub mod media_catalog;
pub mod media_env;
pub mod media_job;
pub mod media_plan;

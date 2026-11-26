//! Shared test data (aipro's tests/_fixtures.ts): a machine with one 24 GB GPU and a few models.
#![allow(dead_code)]

use aipro_contract::{Need, Quality, Task, TaskId};
use aipro_pick::models::{Model, RuntimeId, tasks_of};
use aipro_pick::pick::{Ctx, Pick};
use aipro_runners::hw::{Gpu, Hw};

pub const GB: f64 = 1e9;

/// `sizeGB * 1e9` bytes, as the TS fixtures write them.
pub fn b(gb: f64) -> u64 {
    (gb * GB) as u64
}

/// An Ollama model: its tasks from its name.
pub fn model(name: &str, size_gb: f64) -> Model {
    Model { tasks: tasks_of(name, &[]), size_b: b(size_gb), ..Model::new(name, RuntimeId::Ollama, true) }
}

pub fn hw() -> Hw {
    Hw {
        gpus: vec![Gpu {
            id: "nvidia:0".into(),
            name: "GPU".into(),
            total_b: b(24.0),
            used_b: b(2.0),
            util: 0.0,
            display: true,
            procs: None,
        }],
        ram_total_b: b(64.0),
        ram_used_b: b(16.0),
        cpu: "cpu".into(),
        cores: 16,
        cpu_load: 5.0,
    }
}

pub fn models() -> Vec<Model> {
    vec![
        model("small:2b", 2.0),
        model("mid:8b", 6.0),
        model("big:30b", 20.0),
        model("nomic-embed-text", 0.3),
        model("llava:7b", 7.0),
        Model { paid: true, ..model("giant:cloud", 0.0) },
    ]
}

/// lib.test.ts's context: 24 GB of VRAM (22 free), 48 GB of free RAM, 2 requests per model.
pub fn ctx(models: &[Model]) -> Ctx<'_> {
    Ctx {
        models,
        vram_total_b: b(24.0),
        vram_free_b: b(22.0),
        ram_free_b: b(48.0),
        busy: Default::default(),
        preferred: Default::default(),
        max_parallel: 2,
    }
}

pub fn task(t: TaskId) -> Need {
    Need { task: Some(Task::Id(t)), ..Need::default() }
}
pub fn cap(c: aipro_contract::Cap) -> Need {
    Need { task: Some(Task::Cap(c)), ..Need::default() }
}
pub fn at(n: Need, q: Quality) -> Need {
    Need { quality: Some(q), ..n }
}

/// "ollama/mid:8b (quality)" or "unsupported: why".
pub fn got(p: &Pick) -> String {
    match p {
        Ok(p) => format!("{} ({})", p.model.id, p.why.as_str()),
        Err(d) => format!("{}: {}", d.kind.as_str(), d.reason),
    }
}

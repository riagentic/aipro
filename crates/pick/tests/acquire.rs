//! aipro's tests/acquire.test.ts (whereIs is the UI's, not ported here).

mod common;

use aipro_contract::{Cap, ModelState, Task, TaskId};
use aipro_media::catalog::{Engine, Entry};
use aipro_pick::acquire::{HfFile, Spec, cant_run, cant_store, choose_file, entry_of, parse_spec};
use aipro_pick::listing::listing;
use aipro_pick::models::Model;
use aipro_pick::pick::Ctx;
use aipro_runners::hw::GB;
use common::model;

fn f(path: &str, size_b: u64) -> HfFile {
    HfFile { path: path.into(), size_b }
}
fn spec(repo: &str, quant: Option<&str>, file: Option<&str>) -> Spec {
    Spec { repo: repo.into(), file: file.map(Into::into), quant: quant.map(Into::into) }
}

#[test]
fn parse_spec_hf_repo_quant_file_and_hugging_face_urls() {
    assert_eq!(parse_spec("hf:org/M-GGUF"), Some(spec("org/M-GGUF", None, None)));
    assert_eq!(parse_spec("hf:org/M-GGUF:q8_0").unwrap().quant.as_deref(), Some("Q8_0"));
    assert_eq!(parse_spec("hf:org/M-GGUF/sub/m.gguf").unwrap().file.as_deref(), Some("sub/m.gguf"));
    assert_eq!(
        parse_spec("https://huggingface.co/org/M/resolve/main/a/m.gguf"),
        Some(spec("org/M", None, Some("a/m.gguf")))
    );
    assert_eq!(parse_spec("ollama/qwen3:1.7b"), None);
    assert_eq!(parse_spec("hf:no-slash"), None);
}

fn repo() -> Vec<HfFile> {
    vec![
        f("M-8B-Q8_0.gguf", 8 * GB),
        f("M-8B-Q4_K_M.gguf", 5 * GB),
        f("big/M-70B-Q4_K_M-00001-of-00002.gguf", 20 * GB),
        f("big/M-70B-Q4_K_M-00002-of-00002.gguf", 20 * GB),
        f("mmproj-M-F16.gguf", GB),
        f("mmproj-M-Q8_0.gguf", GB / 2),
        f("README.md", 10),
    ]
}

#[test]
fn choose_file_q4_k_m_by_default_the_asked_quant_else_why_not() {
    let r = repo();
    assert_eq!(choose_file(&spec("r", None, None), &r), Ok(&r[1]));
    assert_eq!(choose_file(&spec("r", Some("Q8_0"), None), &r), Ok(&r[0]));
    assert!(choose_file(&spec("r", Some("Q2_K"), None), &r).unwrap_err().contains("has: Q8_0, Q4_K_M"));
    assert!(choose_file(&spec("r", None, None), &r[6..]).unwrap_err().contains("no GGUF"));
    assert_eq!(choose_file(&spec("r", None, Some("README.md")), &r), Ok(&r[6]));
}

fn also(e: &Entry) -> Vec<&str> {
    e.also.iter().flatten().map(|x| x.file.as_str()).collect()
}

#[test]
fn a_name_that_would_leave_its_folder_is_no_model() {
    for name in ["...gguf", ".gguf", "..gguf"] {
        assert!(entry_of("o/x", &f(name, 1), &[]).unwrap_err().contains("not a usable"), "{name}");
    }
}

#[test]
fn entry_of_gguf_with_its_vision_adapter_f16_and_shards() {
    let r = repo();
    let e = entry_of("org/M", &r[1], &r).unwrap();
    assert_eq!(
        (e.id.as_str(), e.engine, e.params.as_str(), e.quant.as_str()),
        ("M-8B-Q4_K_M", Engine::Llama, "8B", "Q4_K_M")
    );
    assert!(e.tasks.contains(&Cap::Vision) && e.tasks.contains(&Cap::Text));
    assert_eq!(also(&e), ["mmproj-M-F16.gguf"]);
    assert_eq!(e.url.as_deref(), Some("https://huggingface.co/org/M/resolve/main/M-8B-Q4_K_M.gguf"));
    let big = entry_of("org/M", &r[2], &r).unwrap();
    assert_eq!(big.id, "M-70B-Q4_K_M");
    assert_eq!(also(&big), ["M-70B-Q4_K_M-00002-of-00002.gguf"]);
    assert!(!big.tasks.contains(&Cap::Vision), "no adapter in its folder");
}

#[test]
fn entry_of_whisper_piper_voices_anything_else_says_why() {
    let w = entry_of("o/w", &f("ggml-small.bin", 1), &[]).unwrap();
    assert_eq!((w.id.as_str(), w.engine, w.tasks), ("ggml-small", Engine::Whisper, vec![Cap::Transcribe]));
    let files = [f("fr/x/fr_FR-siwis-medium.onnx", 60), f("fr/x/fr_FR-siwis-medium.onnx.json", 5)];
    let v = entry_of("o/p", &files[0], &files).unwrap();
    assert_eq!(
        (v.id.as_str(), v.engine, v.langs.clone(), also(&v)),
        (
            "piper-fr_FR-siwis-medium",
            Engine::Speech,
            Some(vec!["fr".to_string()]),
            vec!["fr_FR-siwis-medium.onnx.json"]
        )
    );
    assert!(entry_of("o/x", &f("model.safetensors", 1), &[]).unwrap_err().contains("no engine"));
    let r = repo();
    assert!(entry_of("o/x", &r[4], &r).unwrap_err().contains("vision adapter"));
}

#[test]
fn cant_run_cant_store_refuse_what_the_machine_cant_hold() {
    let r = repo();
    let e = entry_of("org/M", &r[1], &r).unwrap();
    assert_eq!(cant_run(&e, 6 * GB, 24 * GB), None);
    assert!(cant_run(&e, 30 * GB, 24 * GB).unwrap().contains("needs ~34.5 GB"));
    assert_eq!(cant_run(&Entry { engine: Engine::Speech, ..e }, 99 * GB, 1), None); // CPU
    // keeps max(10 GB, 5%) of the disk free
    assert_eq!(cant_store(5 * GB, 100 * GB, 1000 * GB), None);
    assert!(cant_store(5 * GB, 14 * GB, 100 * GB).unwrap().contains("keeps 10.0 GB"));
    assert!(cant_store(5 * GB, 120 * GB, 4000 * GB).unwrap().contains("keeps 200.0 GB"));
}

fn listed() -> Vec<Model> {
    vec![
        model("small:2b", 2.0),
        Model { loaded: true, ..model("mid:8b", 6.0) },
        Model { download_b: Some(5 * GB), ..model("get:8b", 5.0) },
        model("huge:70b", 40.0),
        Model { paid: true, ..model("cloud:x", 0.0) },
        model("nomic-embed-text", 0.3),
    ]
}

fn ctx(models: &[Model]) -> Ctx<'_> {
    Ctx {
        models,
        vram_total_b: 20 * GB,
        vram_free_b: 20 * GB,
        ram_free_b: 8 * GB,
        busy: Default::default(),
        preferred: Default::default(),
        max_parallel: 4,
    }
}

#[test]
fn listing_the_default_first_then_on_disk_then_downloads() {
    let ms = listed();
    let l = listing(&ctx(&ms), Some(Task::Cap(Cap::Text)));
    let rows: Vec<_> = l.iter().map(|m| (m.id.as_str(), m.state, m.default_for.clone())).collect();
    assert_eq!(
        rows,
        [
            ("ollama/mid:8b", ModelState::Loaded, vec![TaskId::TextChat]),
            ("ollama/small:2b", ModelState::OnDisk, vec![]),
            ("ollama/get:8b", ModelState::Download, vec![]),
        ]
    );
    assert_eq!(l[0].tiers[&TaskId::TextChat], aipro_contract::Quality::Normal);
    // no task: every task's default is marked
    let all = listing(&ctx(&ms), None);
    assert!(all.iter().any(|m| m.default_for.contains(&TaskId::TextTranslate)));
    // an embedding model serves no task, so it is not listed
    assert!(!all.iter().any(|m| m.id == "ollama/nomic-embed-text"));
    assert!(!all.iter().any(|m| m.id.contains("huge") || m.id.contains("cloud")));
}

#[test]
fn a_diffusers_repo_the_media_engine_runs_the_whole_pipeline() {
    let files = [
        f("model_index.json", 500),
        f("README.md", 900),
        f("scheduler/scheduler_config.json", 400),
        f("transformer/d-00001-of-00002.safetensors", 10 * GB),
        f("transformer/d-00002-of-00002.safetensors", 4 * GB),
        f("text_encoder/model.safetensors", 8 * GB),
        f("vae/diffusion_pytorch_model.safetensors", GB),
        f("vae/diffusion_pytorch_model.fp16.safetensors", GB / 2),
        f("vae/diffusion_pytorch_model.bin", GB),
        f("tokenizer/spiece.model", 800),
    ];
    let sp = parse_spec("hf:org/Wan2.1-T2V-1.3B-Diffusers").unwrap();
    let file = choose_file(&sp, &files).unwrap();
    assert_eq!(file.path, "model_index.json");
    let e = entry_of(&sp.repo, file, &files).unwrap();
    assert_eq!(e.engine, Engine::Media);
    assert_eq!(e.tasks, [Cap::Video]);
    assert_eq!(e.size_b, 23 * GB);
    assert_eq!(e.media.as_ref().unwrap().need_b, 18 * GB); // largest part (14) + room (4)
    // A JS pattern (its lookahead is beyond the regex crate): the text TS writes, which keeps configs,
    // the tokenizer and plain .safetensors — no README, fp16 copy or .bin twin.
    assert_eq!(
        e.snaps.unwrap()[0].include.as_deref(),
        Some(
            r"^(model_index\.json|[^/]+/(?!.*\.(safetensors|bin|pt|pth|ckpt|onnx|gguf|msgpack|h5)$).+|transformer/d-00001-of-00002\.safetensors|transformer/d-00002-of-00002\.safetensors|text_encoder/model\.safetensors|vae/diffusion_pytorch_model\.safetensors)$"
        )
    );
    let audio = entry_of("org/stable-audio-open", &f("model_index.json", 1), &[f("transformer/x.safetensors", GB)]);
    assert!(audio.unwrap_err().contains("audio pipeline"));
    let img = entry_of("org/img", &f("model_index.json", 1), &[f("unet/x.safetensors", GB)]).unwrap();
    assert_eq!(img.tasks, [Cap::Image]);
}

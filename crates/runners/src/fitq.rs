//! TensorFold (github.com/ashhart/TensorFold, Apache-2.0), as aktor-lab extended it for FITQ
//! packs (commit 1b61bf0da): `tensorfold-native serve` runs a Qwen4-35B-A3B FITQ pack (a folder:
//! `model.fitq` and its tokenizer files) on one Blackwell card, with the DFlash 2 drafter and suffix
//! drafting. The recipe and its numbers are qwen-fitq's, measured on a 24 GB RTX PRO 4000
//! Blackwell: every expert on the card from 21.5 GiB free, else hybrid (the most-used experts on
//! the card, the rest from pinned RAM). Pure: names and numbers in, a plan, argv and env out.

use std::sync::LazyLock;

use regex::Regex;

use crate::llama_plan::Plan;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// The drafter's folder, looked for beside the pack's folder.
pub const DRAFTER: &str = "Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw";
/// The context it is started with (the recipe's: the GPU-only room below was measured at it).
pub const CONTEXT: u64 = 32_768;
/// Room a reply's reasoning gets on top of its answer's `max_tokens`.
const THINKING_RESERVE: u64 = 16_384;

/// Free card memory from which every expert stays on it: 20.5 GiB had no room, 23.9 GiB had.
const GPU_ONLY_B: u64 = 21_500 * MIB;
/// Under this not even hybrid starts: 11.8 GiB of weights stay on the card whatever the plan.
const HYBRID_FLOOR_B: u64 = 13_000 * MIB;
/// Hybrid pins ~14.5 GiB of the model in RAM.
const HYBRID_RAM_B: u64 = 15 * GIB;
/// The n-gram table (~20.8 GB): held in RAM when that much is free, else mapped from the page
/// cache (the recipe's rule for small hosts; it loads instead of being OOM-killed).
const NGRAM_B: u64 = 20_800_000_000;
/// Expert lines of 256 hybrid keeps on the card: the recipe's 4.00 bpw preset.
pub const HYBRID_LINES: u32 = 128;

/// A Qwen4-35B-A3B FITQ pack's folder name (fine-tunes too: `Swift-…-Uncensored-Heretic-…`); the
/// drafter's folder is not a model.
static PACK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i-u)^(?:[\w.]+-)*Qwen4-35B-A3B-(?:[\w.]+-)*FITQ-\d+(?:\.\d+)?bpw$").unwrap());

/// The model a FITQ weights file stands for: its folder's name (the engine serves it so), or None.
pub fn fitq_pack(path: &str) -> Option<&str> {
    let mut parts = path.rsplit('/');
    let (file, dir) = (parts.next()?, parts.next()?);
    let ok = file.ends_with(".fitq") && file != "drafter.fitq" && PACK.is_match(dir);
    (ok && !dir.to_ascii_lowercase().contains("dflash")).then_some(dir)
}

/// What one card holds with every expert on it.
pub fn fitq_need_b() -> u64 {
    GPU_ONLY_B
}

/// The one placement decision. `room`: each Blackwell card's free memory after its reserve, the
/// referee's order (no monitor first, roomiest first); `ram_b`: free RAM.
/// - the first card has room for every expert: there, alone; the n-gram table in RAM when it fits;
/// - else hybrid on that card, the whole card, with the RAM for the pinned experts;
/// - else None: no room.
pub fn fitq_plan(room: &[u64], ram_b: u64) -> Option<Plan> {
    let best = *room.first()?;
    let on = |b: u64| std::iter::once(b).chain(room[1..].iter().map(|_| 0)).collect();
    let plan = |vram_b, ram_b, hybrid| Plan { ngl: 0, n_cpu_moe: 0, split: vec![], vram_b, ram_b, hybrid };
    if best >= GPU_ONLY_B {
        return Some(plan(on(GPU_ONLY_B), if ram_b >= NGRAM_B { NGRAM_B } else { 0 }, false));
    }
    (best >= HYBRID_FLOOR_B && ram_b >= HYBRID_RAM_B).then(|| plan(on(best), HYBRID_RAM_B, true))
}

/// `tensorfold-native serve PACK` with the recipe's flags: one request at a time, an fp8 cache.
pub fn fitq_args(pack: &str, drafter: &str, port: u16) -> Vec<String> {
    let (ctx, think, port) = (CONTEXT.to_string(), THINKING_RESERVE.to_string(), port.to_string());
    [
        "serve",
        pack,
        "--backend",
        "cuda",
        "--drafter",
        drafter,
        "--context",
        &ctx,
        "--parallel",
        "1",
        "--kv-cache",
        "fp8",
        "--thinking-reserve",
        &think,
        "--no-update-check",
        "--host",
        "127.0.0.1",
        "--port",
        &port,
    ]
    .map(String::from)
    .into()
}

/// The engine's environment for a plan on card `gpu` (nvidia-smi's number). `profile`: the expert
/// ranking hybrid keeps the top of on the card.
pub fn fitq_env(gpu: &str, p: &Plan, profile: &str) -> Vec<(String, String)> {
    let mut e = vec![("TF_DFLASH2_SUFFIX", "1".to_string()), ("CUDA_DEVICE_ORDER", "PCI_BUS_ID".into())];
    e.push(("CUDA_VISIBLE_DEVICES", gpu.into()));
    if p.hybrid {
        e.extend([
            ("TF_FITQ_EXPERT_OFFLOAD", "1".to_string()),
            ("TF_FITQ_EXPERT_LINES", HYBRID_LINES.to_string()),
            ("TF_FITQ_EXPERT_PROFILE", profile.into()),
            ("TF_FLASHNEXT_CHUNK", "512".into()),
            ("TENSORFOLD_MEMORY_RESERVE_GIB", "0.75".into()),
        ]);
    }
    if p.hybrid || p.ram_b < NGRAM_B {
        e.push(("TF_FLASHNEXT_PLE_HOLD", "mapped".into()));
    }
    e.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}

/// TensorFold's `/health` says the model is up: `status: "ok"` or `ok: true`, never `loaded: false`.
pub fn fitq_healthy(body: &serde_json::Value) -> bool {
    let up = body["status"] == "ok" || body["ok"] == true;
    up && body["loaded"] != false
}

#[cfg(test)]
mod tests {
    use super::*;

    const HERETIC: &str = "/opt/models/fitq/Swift-Qwen4-35B-A3B-Uncensored-Heretic-FITQ-4.00bpw/model.fitq";

    fn env_of<'a>(e: &'a [(String, String)], k: &str) -> Option<&'a str> {
        e.iter().find(|x| x.0 == k).map(|x| x.1.as_str())
    }

    #[test]
    fn qwen4_packs_by_folder_never_the_drafter_or_another_model() {
        assert_eq!(fitq_pack(HERETIC), Some("Swift-Qwen4-35B-A3B-Uncensored-Heretic-FITQ-4.00bpw"));
        assert_eq!(fitq_pack("/p/Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq"), Some("Qwen4-35B-A3B-FITQ-4.00bpw"));
        // a converter names the weights after its publisher
        assert!(fitq_pack("/p/Swift-Qwen4-35B-A3B-FITQ-4.00bpw/Swift-FITQ-4.00bpw-me.fitq").is_some());
        for p in [
            "/p/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq",
            "/p/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/model.fitq",
            "/p/SmolLM2-135M-Instruct-FITQ-4.00bpw/model.fitq",
            "/p/Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq.part",
            "/p/Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq.sha256",
            "model.fitq",
        ] {
            assert_eq!(fitq_pack(p), None, "{p}");
        }
    }

    #[test]
    fn all_on_the_roomiest_card_from_21_5_gib() {
        let p = fitq_plan(&[23_972 * MIB, 16_000 * MIB], 100 * GIB).unwrap();
        assert_eq!((p.vram_b.clone(), p.ram_b, p.hybrid), (vec![GPU_ONLY_B, 0], NGRAM_B, false));
        let e = fitq_env("1", &p, "/c/x.prof");
        assert_eq!([env_of(&e, "CUDA_VISIBLE_DEVICES"), env_of(&e, "TF_DFLASH2_SUFFIX")], [Some("1"), Some("1")]);
        assert_eq!(env_of(&e, "TF_FLASHNEXT_PLE_HOLD"), None, "the n-gram table held in RAM");
        assert_eq!(env_of(&e, "TF_FITQ_EXPERT_OFFLOAD"), None);
        // little free RAM: the table mapped, nothing counted against RAM
        let p = fitq_plan(&[22 * GIB], 8 * GIB).unwrap();
        assert_eq!((p.ram_b, env_of(&fitq_env("0", &p, ""), "TF_FLASHNEXT_PLE_HOLD")), (0, Some("mapped")));
    }

    #[test]
    fn hybrid_on_a_smaller_card_else_refused() {
        let p = fitq_plan(&[16 * GIB, 2 * GIB], 64 * GIB).unwrap();
        assert_eq!((p.vram_b.clone(), p.ram_b, p.hybrid), (vec![16 * GIB, 0], HYBRID_RAM_B, true));
        let e = fitq_env("0", &p, "/c/x.prof");
        assert_eq!(env_of(&e, "TF_FITQ_EXPERT_LINES"), Some("128"));
        assert_eq!(env_of(&e, "TF_FITQ_EXPERT_PROFILE"), Some("/c/x.prof"));
        assert_eq!(env_of(&e, "TF_FLASHNEXT_PLE_HOLD"), Some("mapped"));
        assert_eq!(fitq_plan(&[16 * GIB], 8 * GIB), None, "too little RAM for the pinned experts");
        assert_eq!(fitq_plan(&[12 * GIB, 12 * GIB], 100 * GIB), None, "never split over cards");
        assert_eq!(fitq_plan(&[], 100 * GIB), None);
    }

    #[test]
    fn the_recipes_flags() {
        let a = fitq_args("/m/pack", "/m/drafter", 9);
        let at = |f: &str| a[a.iter().position(|x| x == f).unwrap() + 1].as_str();
        assert_eq!(a[..2], ["serve", "/m/pack"]);
        assert_eq!(
            [at("--drafter"), at("--context"), at("--parallel"), at("--kv-cache"), at("--port")],
            ["/m/drafter", "32768", "1", "fp8", "9"]
        );
    }

    #[test]
    fn healthy_only_once_loaded() {
        use serde_json::json;
        assert!(fitq_healthy(&json!({"status": "ok"})));
        assert!(fitq_healthy(&json!({"ok": true, "loaded": true})));
        assert!(!fitq_healthy(&json!({"status": "ok", "loaded": false})));
        assert!(!fitq_healthy(&json!({"status": "loading"})));
    }
}

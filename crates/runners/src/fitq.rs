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
/// The context it is started with when it is not the coding model (the recipe's: the GPU-only room
/// below was measured at it).
pub const CONTEXT: u64 = 32_768;
/// The engine's longest context (`--context` takes at most 262 144).
pub const MAX_CONTEXT: u64 = 262_144;
/// Room a reply's reasoning gets on top of its answer's `max_tokens`.
const THINKING_RESERVE: u64 = 16_384;

/// Free card memory from which every expert stays on it: 20.5 GiB had no room, 23.9 GiB had.
const GPU_ONLY_B: u64 = 21_500 * MIB;
/// Hybrid pins ~14.5 GiB of the model in RAM.
const HYBRID_RAM_B: u64 = 15 * GIB;
/// The n-gram table (~20.8 GB): held in RAM when that much is free, else mapped from the page
/// cache (the recipe's rule for small hosts; it loads instead of being OOM-killed).
const NGRAM_B: u64 = 20_800_000_000;
/// Expert lines per layer: hybrid keeps the most-used of them on the card.
const ALL_LINES: u64 = 256;
/// Fewer lines than this on the card: too slow to be worth it, a shorter context instead.
const MIN_LINES: u64 = 64;
/// One expert line on the card (4.00 bpw): 128 lines 14.08 GiB, 192 lines 18.77 GiB, measured.
const LINE_B: u64 = 75 * MIB;
/// What hybrid holds on the card besides its lines and its stream: the model without lines
/// (4.70 GiB), CUDA and the drafter (1.07 GiB), the engine's reserve (0.75 GiB) and room for wide
/// prompt passes (0.5 GiB).
const OFFLOAD_FIXED_B: u64 = 7_250 * MIB;
/// Kept free for reading images (`--vision`): the tower's work while it reads a request's
/// pictures, held once grown. Measured: one 448 px image +0.13 GiB, one 2048 px +0.52 GiB, four
/// 4096 px (the request's 4 096-token budget) +1.23 GiB, the most.
const IMAGE_B: u64 = 1_536 * MIB;
/// The most images one request may hold (`--vision-max-images`, its default): [`IMAGE_B`] is
/// measured at that many. An agent sends its whole history: aipro keeps the newest this many.
pub const MAX_IMAGES: usize = 4;
/// One stream's caches (fp8 KV, the drafter's KV) per token, and their fixed part: 0.64 GiB at
/// 32K, 3.65 GiB at 256K, measured.
const TOKEN_B: u64 = 14_090;
const STREAM_FIXED_B: u64 = 220 * MIB;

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

/// A pack's `config.json` names a vision tower: the converter packs it (int8) and TensorFold reads
/// `image_url` parts with it.
pub fn fitq_sees(config: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(config).is_ok_and(|c| c["vision_config"].is_object())
}

/// What reading images keeps free on the card.
fn image_b(sees: bool) -> u64 {
    if sees { IMAGE_B } else { 0 }
}

/// What one card holds with every expert on it, at the recipe's context.
pub fn fitq_need_b(sees: bool) -> u64 {
    GPU_ONLY_B + image_b(sees)
}

fn stream_b(ctx: u64) -> u64 {
    STREAM_FIXED_B + ctx * TOKEN_B
}

fn gpu_only_b(ctx: u64) -> u64 {
    GPU_ONLY_B + stream_b(ctx) - stream_b(CONTEXT)
}

/// How it runs on a card with `room_b` free: the longest context up to `want` (halving, never
/// under CONTEXT) at which every expert stays on the card, else (`hybrid`) as many expert lines as
/// fit there, the rest from RAM. None: no room even at CONTEXT.
pub fn fitq_shape(room_b: u64, want: u64, hybrid: bool) -> Option<(u64, Option<u32>)> {
    let lines = |ctx| {
        let n = room_b.checked_sub(OFFLOAD_FIXED_B + stream_b(ctx))? / LINE_B;
        (n >= MIN_LINES).then_some(n.min(ALL_LINES) as u32)
    };
    std::iter::successors(Some(want.min(MAX_CONTEXT)), |&c| (c / 2 >= CONTEXT).then_some(c / 2)).find_map(|c| {
        if room_b >= gpu_only_b(c) { Some((c, None)) } else { hybrid.then(|| lines(c)).flatten().map(|l| (c, Some(l))) }
    })
}

/// The one placement decision, at a context up to `want`. `room`: each Blackwell card's free
/// memory after its reserve, the referee's order (no monitor first, roomiest first); `ram_b`: free
/// RAM.
/// - the first card holds every expert: there, alone; the n-gram table in RAM when it fits;
/// - else hybrid on that card, the whole card, with the RAM for the pinned experts;
/// - else None: no room.
pub fn fitq_plan(room: &[u64], ram_b: u64, want: u64, sees: bool) -> Option<Plan> {
    let best = *room.first()?;
    let on = |b: u64| std::iter::once(b).chain(room[1..].iter().map(|_| 0)).collect();
    let plan = |vram_b, ram_b, hybrid| Plan { ngl: 0, n_cpu_moe: 0, split: vec![], vram_b, ram_b, hybrid };
    match fitq_shape(best.checked_sub(image_b(sees))?, want, ram_b >= HYBRID_RAM_B)? {
        (ctx, None) => {
            let ngram = if ram_b >= NGRAM_B { NGRAM_B } else { 0 };
            Some(plan(on(gpu_only_b(ctx) + image_b(sees)), ngram, false))
        }
        (_, Some(_)) => Some(plan(on(best), HYBRID_RAM_B, true)),
    }
}

/// The context and expert lines a plan from `fitq_plan(.., want, sees)` runs with.
pub fn fitq_run(p: &Plan, want: u64, sees: bool) -> (u64, Option<u32>) {
    let room = p.vram_b.first().copied().unwrap_or(0).saturating_sub(image_b(sees));
    fitq_shape(room, want, p.hybrid).unwrap_or((CONTEXT, None))
}

/// `tensorfold-native serve PACK` with the recipe's flags: one request at a time, an fp8 cache;
/// `sees`: its image tower on (`--vision`, off by default).
pub fn fitq_args(pack: &str, drafter: &str, ctx: u64, port: u16, sees: bool) -> Vec<String> {
    let (ctx, think, port) = (ctx.to_string(), THINKING_RESERVE.to_string(), port.to_string());
    let images = MAX_IMAGES.to_string();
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
    .into_iter()
    .chain(if sees { vec!["--vision", "--vision-max-images", &images] } else { vec![] })
    .map(String::from)
    .collect()
}

/// The engine's environment for a plan on card `gpu` (nvidia-smi's number). `lines`: hybrid's
/// expert lines on the card; `profile`: the expert ranking it keeps the top of; `libs`: the
/// loader path that holds cuBLASLt 13 for the image tower.
pub fn fitq_env(gpu: &str, p: &Plan, lines: Option<u32>, profile: &str, libs: Option<&str>) -> Vec<(String, String)> {
    let mut e = vec![("TF_DFLASH2_SUFFIX", "1".to_string()), ("CUDA_DEVICE_ORDER", "PCI_BUS_ID".into())];
    e.extend(libs.map(|l| ("LD_LIBRARY_PATH", l.to_string())));
    e.push(("CUDA_VISIBLE_DEVICES", gpu.into()));
    if let Some(l) = lines.filter(|_| p.hybrid) {
        e.extend([
            ("TF_FITQ_EXPERT_OFFLOAD", "1".to_string()),
            ("TF_FITQ_EXPERT_LINES", l.to_string()),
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
    fn all_on_the_roomiest_card_from_21_5_gib_at_32k() {
        let p = fitq_plan(&[23_972 * MIB, 16_000 * MIB], 100 * GIB, CONTEXT, false).unwrap();
        assert_eq!((p.vram_b.clone(), p.ram_b, p.hybrid), (vec![GPU_ONLY_B, 0], NGRAM_B, false));
        assert_eq!(fitq_run(&p, CONTEXT, false), (CONTEXT, None));
        let e = fitq_env("1", &p, None, "/c/x.prof", None);
        assert_eq!([env_of(&e, "CUDA_VISIBLE_DEVICES"), env_of(&e, "TF_DFLASH2_SUFFIX")], [Some("1"), Some("1")]);
        assert_eq!(env_of(&e, "TF_FLASHNEXT_PLE_HOLD"), None, "the n-gram table held in RAM");
        assert_eq!(env_of(&e, "TF_FITQ_EXPERT_OFFLOAD"), None);
        // little free RAM: the table mapped, nothing counted against RAM
        let p = fitq_plan(&[22 * GIB], 8 * GIB, CONTEXT, false).unwrap();
        assert_eq!((p.ram_b, env_of(&fitq_env("0", &p, None, "", None), "TF_FLASHNEXT_PLE_HOLD")), (0, Some("mapped")));
    }

    #[test]
    fn a_pack_sees_when_its_config_names_a_vision_tower() {
        assert!(fitq_sees(r#"{"model_type":"qwen4_moe","vision_config":{"depth":27}}"#));
        assert!(!fitq_sees(r#"{"model_type":"qwen4_moe"}"#));
        assert!(!fitq_sees("not json"));
    }

    #[test]
    fn the_longest_context_with_the_most_lines_that_fit() {
        // a whole 24 GB card at 256K: every expert no longer fits, hybrid keeps ~170 lines on it
        let p = fitq_plan(&[23_400 * MIB], 100 * GIB, MAX_CONTEXT, false).unwrap();
        assert!(p.hybrid);
        let (ctx, lines) = fitq_run(&p, MAX_CONTEXT, false);
        assert_eq!((ctx, lines), (MAX_CONTEXT, Some(165)));
        assert_eq!(env_of(&fitq_env("1", &p, lines, "/c/x.prof", None), "TF_FITQ_EXPERT_LINES"), Some("165"));
        // measured: 20 741 MiB free held 128 lines at 256K, not 192
        let (_, l) = fitq_shape(20_741 * MIB, MAX_CONTEXT, true).unwrap();
        assert!((128..192).contains(&l.unwrap()), "{l:?}");
        // 512K asked: the engine's 256K; a 32 GB card holds it all
        assert_eq!(fitq_shape(31 * GIB, 1 << 19, true), Some((MAX_CONTEXT, None)));
        // too small for 64 lines at 256K: a shorter context first, not fewer lines
        let (ctx, l) = fitq_shape(14 * GIB, MAX_CONTEXT, true).unwrap();
        assert!(ctx < MAX_CONTEXT && l.unwrap() >= 64, "{ctx} {l:?}");
        // without RAM for hybrid: all on the card at the longest context that allows it
        assert_eq!(
            fitq_plan(&[23_400 * MIB], 8 * GIB, MAX_CONTEXT, false).map(|p| fitq_run(&p, MAX_CONTEXT, false)),
            Some((131_072, None))
        );
    }

    #[test]
    fn refused_without_room() {
        assert_eq!(fitq_plan(&[16 * GIB], 8 * GIB, CONTEXT, false), None, "too little RAM for the pinned experts");
        assert_eq!(fitq_plan(&[9 * GIB, 9 * GIB], 100 * GIB, CONTEXT, false), None, "never split over cards");
        assert_eq!(fitq_plan(&[], 100 * GIB, CONTEXT, false), None);
    }

    #[test]
    fn the_recipes_flags() {
        let a = fitq_args("/m/pack", "/m/drafter", MAX_CONTEXT, 9, false);
        let at = |f: &str| a[a.iter().position(|x| x == f).unwrap() + 1].as_str();
        assert_eq!(a[..2], ["serve", "/m/pack"]);
        assert_eq!(
            [at("--drafter"), at("--context"), at("--parallel"), at("--kv-cache"), at("--port")],
            ["/m/drafter", "262144", "1", "fp8", "9"]
        );
    }

    #[test]
    fn reading_images_turns_the_tower_on_and_keeps_its_room() {
        assert!(!fitq_args("/m/p", "/m/d", CONTEXT, 9, false).iter().any(|a| a == "--vision"));
        let a = fitq_args("/m/p", "/m/d", CONTEXT, 9, true);
        assert_eq!(a[a.len() - 3..], ["--vision", "--vision-max-images", "4"]);
        let p = fitq_plan(&[23_400 * MIB], 100 * GIB, MAX_CONTEXT, true).unwrap();
        let (seeing, blind) = (fitq_run(&p, MAX_CONTEXT, true).1.unwrap(), fitq_run(&p, MAX_CONTEXT, false).1.unwrap());
        let gave = u64::from(blind - seeing);
        assert!(
            (IMAGE_B / LINE_B..=IMAGE_B.div_ceil(LINE_B)).contains(&gave),
            "lines give way to the image room: {gave}"
        );
        // every expert on the card: the plan claims the image room too
        let p = fitq_plan(&[31 * GIB], 8 * GIB, CONTEXT, true).unwrap();
        assert_eq!(p.vram_b[0], fitq_need_b(true));
        let e = fitq_env("0", &p, None, "", Some("/e/cublas:/usr/x"));
        assert_eq!(env_of(&e, "LD_LIBRARY_PATH"), Some("/e/cublas:/usr/x"));
        assert_eq!(env_of(&fitq_env("0", &p, None, "", None), "LD_LIBRARY_PATH"), None);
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

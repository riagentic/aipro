//! Basalt (github.com/jesdga95/basalt, MIT): a Strata fork rebuilt for
//! Blackwell (sm_120) that runs a model from its own NVFP4 pack on the FP4
//! tensor cores, with a drafter whose every draft the model checks (the
//! answer is plain decoding's). aipro runs llama.master's Basalt build in
//! place. One table row per model it runs ([`MODELS`]), one placement
//! ([`basalt_plan`]) and one argv ([`basalt_args`]). Pure: names and numbers
//! in, a plan and argv out.
//!
//! Measured by llama.master on this machine's RTX PRO 4000 Blackwell (24 GB),
//! its prose / code bench prompts:
//! - Inkling 2 Mini (2026-11-25, one card): 126.5 / 166.9 tok/s, against
//!   Strata's 48.9 / 43.4 and llama.cpp's 35.7 / 27.4 (Q4_K_M).
//! - Qwen4-35B-A3B (2026-12-08, int8 cache): one card with the DFlash 2
//!   drafter 195.1 / 595.6; a layer split over two cards 137.3 / 150.0 (the
//!   split falls back to the MTP drafter); peer mode refused by Basalt. So
//!   one card, always: a second card adds room, not speed.
//! - Muse Glimmer 1.5 30B (2026-12-19, Basalt v0.10.0, int8 cache, DFlash 2
//!   drafter, the same card and chat requests, median of 3): prose / code /
//!   chat 58.8 / 169.2 / 73.6 tok/s against llama.cpp's 41.4 / 169.4 / 52.2
//!   (UD-Q4_K_XL with its DFlash 2 GGUF), and prompts read 2.3-3.5x faster
//!   (2,302-3,536 tok/s against 1,005-1,145, 15K and 75K tokens).
//! - Basalt v0.11.0 (2026-12-23): Muse Glimmer verifies up to 32 repeated
//!   rows / 64 of a series (`--spec 16`), Qwen4-35B-A3B takes `--spec 32` on
//!   one card with one slot (structured JSON 1,456 → 2,336 tok/s on an RTX
//!   5090) while `--spec` stays 8 by default, and `--ram-reserve-mib` guards
//!   host RAM. aipro sets Qwen4's wider window, keeps the default elsewhere,
//!   and asks for Basalt's 2,048 MiB RAM reserve.

use std::sync::LazyLock;

use regex::Regex;

use crate::llama_plan::Plan;

const MIB: u64 = 1 << 20;

/// One model Basalt runs here, and what was measured about it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BasaltModel {
    pub title: &'static str,
    /// Its packs' file names. A pack is listed, and named, by itself: never
    /// behind a GGUF's id, so a model's id always says what runs.
    files: &'static str,
    /// Cache format: fp16 is exact; int8 halves it (an fp16 scale per 64).
    pub kv: &'static str,
    /// Cache bytes per context token at `kv`.
    kv_tok_b: u64,
    /// The most context it is started with.
    pub ctx: u64,
    /// What one card holds besides the cache with EVERY expert on it.
    resident_b: u64,
    /// What one card holds besides the cache with every expert in RAM: the
    /// floor of a GPU + RAM run. None: never run so (not measured).
    hybrid_floor_b: Option<u64>,
    /// Host RAM a run takes: all on the GPU (with `--mmap-experts` when
    /// `mmap_experts`), and GPU + RAM (the engine's resident expert copy).
    ram_b: u64,
    hybrid_ram_b: u64,
    /// All on the GPU: drop the engine's RAM copy of the experts (nothing
    /// reads it while every expert stays on the card). Measured: same speed.
    mmap_experts: bool,
    /// Engine flags it always takes.
    args: &'static [&'static str],
    /// Draft verification window (`--spec`), when it differs from Basalt's default.
    spec: Option<u32>,
}

/// Basalt's own floor for graphs and scratch, on top of the user's reserve.
const SCRATCH_MIB: u64 = 700;
/// Basalt's default RAM kept free for the system (`--ram-reserve-mib`).
pub const RAM_FLOOR_MIB: u64 = 2_048;

pub static MODELS: [BasaltModel; 3] = [
    BasaltModel {
        title: "Inkling 2 Mini",
        // Its NVFP4 packs only: a GGUF of it (or a fine-tune) runs on llama.cpp.
        files: r"(?i-u)^Inkling-2-Mini-NVFP4[\w-]*\.basalt$",
        kv: "fp16", // exact; never the lossy route/expert-dropping flags
        kv_tok_b: 36_864,
        ctx: 65_536,
        // 20 GiB at 64K (its `loaded` line: 16.0 GiB of weights, 2.25 GiB
        // of cache, graphs and the 700 MiB scratch), less cache and scratch.
        resident_b: (20 << 30) - 65_536 * 36_864 - SCRATCH_MIB * MIB,
        hybrid_floor_b: None,
        ram_b: 1_100_000_000,
        hybrid_ram_b: 1_100_000_000,
        mmap_experts: false,
        args: &[],
        spec: None,
    },
    BasaltModel {
        title: "Qwen4-35B-A3B",
        // Only Basalt's own packs of it: no GGUF of Qwen4 runs on Basalt.
        files: r"(?i-u)^Qwen4-35B-A3B-[\w.-]*\.basalt$",
        // int8: twice the context of fp16 in the same VRAM; no fp8 for it.
        kv: "int8",
        kv_tok_b: 12_357, // `kv slot`: 3,239,177,728 B at 262,144
        // The longest step every expert stays on one card for the whole
        // conversation (VRAM only): 20,866 + 1,544 cache + 700 = 23,110 MiB
        // of the headless card's 23,972 free. 262,144 needs 24,654.
        ctx: 131_072,
        // `/metrics`: all 10,240 experts on the card (18,123,587,584 B) +
        // dense rows, drafters, graphs: 20,866 MiB as nvidia-smi saw it.
        resident_b: 20_866 * MIB,
        // Int8 dense rows (1,355 MiB) and small weights: 1M fp16 fitting one
        // card bounds them at 1,669 MiB; llama.master plans with 1,500.
        hybrid_floor_b: Some(1_669 * MIB),
        // n-gram table (10.7 GiB) + buffers; + the 12.6 GB expert copy.
        ram_b: 12_000_000_000,
        hybrid_ram_b: 30_000_000_000,
        mmap_experts: true,
        // The n-gram table's rows from RAM, not the SSD; image input on
        // (`dynamic` borrows expert slots only while it reads an image).
        args: &["--ple-io", "ram", "--vision", "dynamic"],
        // v0.11.0: one card, one slot verifies up to 32 rows; greedy output is unchanged.
        spec: Some(32),
    },
    BasaltModel {
        title: "Muse Glimmer 1.5 30B",
        // Meta's NVFP4 release, bit for bit (`jesdga/Muse-Glimmer-1.5-
        // Basalt`), listed as itself; the Q4 GGUF is a model of its own, on
        // llama.cpp with its DFlash 2 GGUF (the fallback where Basalt can't run).
        // v0.11.0 also runs the denser MXFP8 pack from Meta's BF16 weights.
        files: r"(?i-u)^Muse-Glimmer-1\.5-30B-(NVFP4|MXFP8)\.basalt$",
        // int8: Basalt's measured default (top-1 93.09% against BF16); the
        // 13 global layers grow with the context, the 39 window rings do not.
        kv: "int8",
        // Basalt's own refusals at 4 slots: 2,887 MiB at 131,072, 5,539 at
        // 524,288 — 7,072 B a token over a 2,003 MiB floor (text only).
        kv_tok_b: 7_072,
        // 512K at 4 requests at once (the user's pick): 23,662 MiB, ~0.3 GiB
        // short of the headless card's ~23,970 free, so it has that card alone.
        ctx: 524_288,
        // Dense: weights, drafter and graphs (17,194 MiB: a 24,467 MiB card
        // with 3,728 used offered 2,845 past them and the 700 reserve) and
        // the 4 slots' windows (the 2,003 MiB floor, and the 229 MiB more it
        // asked for with image input on, 2026-12-23).
        resident_b: (17_194 + 2_232) * MIB,
        hybrid_floor_b: None,
        // Basalt's page-locked checkpoint pool (4 GiB), the server, and the
        // vision tower waiting in page-locked RAM (~1.6 GiB: the pack less
        // its weights and drafter).
        ram_b: 8_000_000_000,
        hybrid_ram_b: 8_000_000_000,
        mmap_experts: false,
        // Images and video: `dynamic` is its only mode; the tower streams into
        // the prompt path's buffers per request, so no VRAM at rest.
        args: &["--max-running", "4", "--vision", "dynamic"],
        spec: None,
    },
];

static FILES: LazyLock<Vec<Regex>> = LazyLock::new(|| MODELS.iter().map(|m| Regex::new(m.files).unwrap()).collect());

/// The Basalt model a file stands for, or None.
pub fn basalt_model(path: &str) -> Option<&'static BasaltModel> {
    let name = path.rsplit('/').next().unwrap_or("");
    MODELS.iter().zip(FILES.iter()).find(|(_, re)| re.is_match(name)).map(|(m, _)| m)
}

/// A Basalt pack of a model in [`MODELS`].
pub fn is_basalt_pack(path: &str) -> bool {
    basalt_model(path).is_some()
}

/// The compute capability Basalt's kernels are built for (sm_120: RTX 50,
/// RTX PRO Blackwell), as nvidia-smi's `compute_cap` prints it. Its FP4 MMA
/// is arch-specific: neither Hopper/B200 (9.0, 10.0) nor, unverified, GB10 (12.1).
const BASALT_CC: &str = "12.0";

/// The cards Basalt runs on, of `cards` (nvidia-smi number, `compute_cap`),
/// in order. Empty: run the model with llama.cpp.
pub fn basalt_cards<'a>(cards: &[(&'a str, &str)]) -> Vec<&'a str> {
    cards.iter().filter(|c| c.1.trim() == BASALT_CC).map(|c| c.0).collect()
}

impl BasaltModel {
    /// This model started with no more than `ctx` tokens of context.
    pub fn at_most(&self, ctx: u64) -> Self {
        Self { ctx: self.ctx.min(ctx), ..*self }
    }
}

fn cache_b(m: &BasaltModel) -> u64 {
    m.kv_tok_b * m.ctx
}

/// What one card holds with every expert on it, for the whole context.
pub fn basalt_need_b(m: &BasaltModel) -> u64 {
    m.resident_b + cache_b(m) + SCRATCH_MIB * MIB
}

/// The one placement decision. `room`: each Basalt card's free memory after
/// its reserve, a GPU without a monitor first and the roomiest first within
/// each (the referee's order); `ram_b`: free RAM.
/// - the first card holds every expert and the whole cache: there, alone
///   (a split is slower, see the module doc), with no RAM copy of the experts;
/// - else, for a model measured so, GPU + RAM on that card: Basalt keeps a
///   RAM copy and computes the experts that do not fit from it (`hybrid`);
/// - else None: no room.
pub fn basalt_plan(m: &BasaltModel, room: &[u64], ram_b: u64) -> Option<Plan> {
    let best = *room.first()?;
    let on = |b: u64| std::iter::once(b).chain(room[1..].iter().map(|_| 0)).collect();
    let plan = |vram_b, ram_b, hybrid| Plan { ngl: 0, n_cpu_moe: 0, split: vec![], vram_b, ram_b, hybrid };
    if best >= basalt_need_b(m) && ram_b >= m.ram_b {
        return Some(plan(on(basalt_need_b(m)), m.ram_b, false));
    }
    let floor = m.hybrid_floor_b? + cache_b(m) + SCRATCH_MIB * MIB;
    (best >= floor && ram_b >= m.hybrid_ram_b).then(|| plan(on(best), m.hybrid_ram_b, true))
}

/// `basalt serve PACK` and the flags its server passes to the engine. `gpu`:
/// nvidia-smi number; `reserve_b`: the user's reserve on that card;
/// `hybrid`: the plan's (GPU + RAM keeps the engine's RAM copy of the experts).
pub fn basalt_args(m: &BasaltModel, pack: &str, gpu: &str, reserve_b: u64, hybrid: bool, port: u16) -> Vec<String> {
    let reserve = SCRATCH_MIB + ((reserve_b + (1 << 19)) >> 20);
    let mut a: Vec<String> =
        ["serve", pack, "--gpu", gpu, "--kv", m.kv, "--max-context", &m.ctx.to_string()].map(String::from).into();
    a.extend(m.args.iter().map(|s| s.to_string()));
    if let Some(n) = m.spec {
        a.extend(["--spec".into(), n.to_string()]);
    }
    // An agent's `max_tokens` past the context's end is shortened to fit, not refused with a 400.
    a.push("--fit-max-tokens".into());
    if m.mmap_experts && !hybrid {
        a.push("--mmap-experts".into());
    }
    a.extend(
        [
            "--vram-reserve-mib",
            &reserve.to_string(),
            "--ram-reserve-mib",
            &RAM_FLOOR_MIB.to_string(),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
        ]
        .map(String::from),
    );
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;
    const INKLING: &str = "/b/packs/Inkling-2-Mini-NVFP4-MX8.basalt";
    const PACK: &str = "/opt/models/qwen4-35b-a3b/Qwen4-35B-A3B-NVFP4.basalt";

    fn at<'a>(a: &'a [String], f: &str) -> &'a str {
        a[a.iter().position(|x| x == f).unwrap() + 1].as_str()
    }

    // llama-plan.test.ts
    #[test]
    fn inkling_2_mini_packs_only_one_card_exact_cache() {
        let lm = "/m/lmstudio/Inkling-2-Mini-GGUF";
        // a GGUF is a model of its own, on llama.cpp: never a stand-in for the pack
        assert!(basalt_model(&format!("{lm}/Inkling-2-Mini-Q4_K_M.gguf")).is_none());
        assert!(basalt_model(&format!("{lm}/Inkling-2-Mini-NVFP4.gguf")).is_none());
        assert!(basalt_model("/m/Qwen3.8-27B-UD-Q4_K_XL.gguf").is_none());
        let m = basalt_model(INKLING).unwrap();
        assert_eq!(basalt_need_b(m), 20 << 30); // as before the table
        let a = basalt_args(m, "/b/p.basalt", "1", 4 << 30, false, 9);
        assert_eq!(a[..2], ["serve", "/b/p.basalt"]);
        assert_eq!(
            [at(&a, "--gpu"), at(&a, "--kv"), at(&a, "--max-context"), at(&a, "--vram-reserve-mib"), at(&a, "--port")],
            ["1", "fp16", "65536", "4796", "9"] // its 700 MiB scratch + the user's reserve
        );
        assert_eq!(at(&a, "--ram-reserve-mib"), "2048"); // Basalt's host RAM floor
        assert!(!a.iter().any(|x| x == "--gpu-mode" || x == "--mmap-experts")); // one card, its RAM copy
    }

    #[test]
    fn shards_case_and_formats() {
        for f in ["Inkling-2-Mini-NVFP4-MX8.basalt", "inkling-2-mini-nvfp4.basalt"] {
            assert!(basalt_model(f).is_some(), "{f}");
        }
        for f in [
            "Inkling-2-Mini-Q4_K_M-00001-of-00002.gguf",
            "Inkling-2-Mini-NVFP4-MX8.basalt.part",
            "Inkling-2-Mini-Uncensored-NVFP4.basalt",
            "Inkling-2-Max-NVFP4.basalt",
        ] {
            assert!(basalt_model(f).is_none(), "{f}");
        }
        // no reserve: the scratch alone; MiB rounded half up
        let m = basalt_model(INKLING).unwrap();
        let reserve = |b| at(&basalt_args(m, "p", "0", b, false, 1), "--vram-reserve-mib").to_string();
        assert_eq!([reserve(0), reserve(1 << 19)], ["700", "701"]);
    }

    #[test]
    fn qwen4_packs_only() {
        let m = basalt_model(PACK).unwrap();
        assert_eq!(m.title, "Qwen4-35B-A3B");
        assert!(is_basalt_pack(PACK));
        assert!(is_basalt_pack(INKLING)); // every Basalt model is listed by its pack
        assert!(basalt_model("/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf").is_none()); // no GGUF runs
        assert!(basalt_model("/m/Qwen4-35B-A3B-NVFP4.basalt.part").is_none());
    }

    #[test]
    fn qwen4_all_on_the_roomiest_card_int8_131k_no_ram_copy() {
        let m = basalt_model(PACK).unwrap();
        // 20,866 + 131,072 × 12,357 B + 700 MiB
        assert_eq!(basalt_need_b(m), 20_866 * MIB + 131_072 * 12_357 + 700 * MIB);
        assert!(basalt_need_b(m) <= 23_972 * MIB, "fits the headless card as measured free");
        // headless card 23.4 GiB free, display card 15.6: the roomiest, alone
        let p = basalt_plan(m, &[23_972 * MIB, 16_000 * MIB], 100 * GB).unwrap();
        assert_eq!((p.vram_b.clone(), p.hybrid, p.ram_b), (vec![basalt_need_b(m), 0], false, 12_000_000_000));
        let a = basalt_args(m, PACK, "1", 0, p.hybrid, 9);
        assert_eq!([at(&a, "--gpu"), at(&a, "--kv"), at(&a, "--max-context")], ["1", "int8", "131072"]);
        assert!(a.iter().any(|x| x == "--mmap-experts") && a.iter().any(|x| x == "--fit-max-tokens"));
        assert_eq!([at(&a, "--ple-io"), at(&a, "--vision"), at(&a, "--spec")], ["ram", "dynamic", "32"]);
        assert_eq!(at(&a, "--ram-reserve-mib"), "2048");
        assert!(!a.iter().any(|x| x == "--gpu-mode")); // never a split: slower than one card
    }

    #[test]
    fn qwen4_roomiest_card_taken_goes_gpu_plus_ram_or_is_refused() {
        let m = basalt_model(PACK).unwrap();
        // another app holds most of the headless card: the display card's 15.6 GiB is the roomiest
        // — GPU + RAM there, the whole card, the RAM copy kept (no --mmap-experts)
        let p = basalt_plan(m, &[16_000 * MIB, 2_000 * MIB], 100 * GB).unwrap();
        assert_eq!((p.vram_b.clone(), p.hybrid, p.ram_b), (vec![16_000 * MIB, 0], true, 30_000_000_000));
        assert!(!basalt_args(m, PACK, "0", 0, true, 9).iter().any(|x| x == "--mmap-experts"));
        // too little RAM for the expert copy: refused, not overcommitted
        assert_eq!(basalt_plan(m, &[16_000 * MIB], 20 * GB), None);
        // all-on-GPU still needs the n-gram table in RAM
        assert_eq!(basalt_plan(m, &[24 * GB], 10 * GB), None);
        // not even the dense rows, scratch and cache: refused
        assert_eq!(basalt_plan(m, &[3 * GB, 3 * GB], 100 * GB), None);
        assert_eq!(basalt_plan(m, &[], 100 * GB), None);
    }

    #[test]
    fn inkling_never_goes_gpu_plus_ram() {
        let m = basalt_model(INKLING).unwrap();
        assert_eq!(basalt_plan(m, &[19 * GB], 100 * GB), None);
        let p = basalt_plan(m, &[21 * GB, 21 * GB], 100 * GB).unwrap();
        assert_eq!((p.vram_b, p.hybrid), (vec![20 << 30, 0], false));
    }

    #[test]
    fn muse_glimmer_nvfp4_pack_is_its_own_model_on_one_card() {
        let m = basalt_model("/opt/models/x/Muse-Glimmer-1.5-30B-NVFP4.basalt").unwrap();
        assert_eq!(m.title, "Muse Glimmer 1.5 30B");
        assert!(is_basalt_pack("/opt/models/x/Muse-Glimmer-1.5-30B-NVFP4.basalt"), "listed as itself");
        for f in [
            "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", // the GGUF: llama.cpp's, never a stand-in
            "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
            "Muse-Glimmer-1.5-30B-Heretic-Q4_K_M.gguf",
            "Muse-Glimmer-30B-Q4_K_M.gguf",
        ] {
            assert!(basalt_model(f).is_none(), "{f}");
        }
        // 19,426 + 524,288 × 7,072 B + 700 MiB: 23,662 MiB, on the headless card's ~23,970 free
        assert_eq!(basalt_need_b(m), 23_662 * MIB);
        assert_eq!(basalt_plan(m, &[20 * GB], 100 * GB), None, "no GPU + RAM for a dense model");
        let p = basalt_plan(m, &[23_972 * MIB, 20 * GB], 100 * GB).unwrap();
        assert_eq!((p.vram_b, p.hybrid), (vec![basalt_need_b(m), 0], false));
        let a = basalt_args(m, "/b/packs/p.basalt", "1", 0, false, 9);
        assert_eq!(
            [at(&a, "--kv"), at(&a, "--max-context"), at(&a, "--max-running"), at(&a, "--vision")],
            ["int8", "524288", "4", "dynamic"]
        );
    }

    #[test]
    fn a_smaller_context_leaves_room_for_others() {
        let m = basalt_model("/m/Muse-Glimmer-1.5-30B-NVFP4.basalt").unwrap().at_most(262_144);
        assert_eq!(basalt_need_b(&m), 21_894 * MIB);
        assert!(basalt_plan(&m, &[21_900 * MIB], 100 * GB).is_some());
        assert_eq!(at(&basalt_args(&m, "p", "0", 0, false, 1), "--max-context"), "262144");
        assert_eq!(m.at_most(1 << 30).ctx, 262_144, "never raised");
    }

    #[test]
    fn blackwell_cards_only() {
        let cards = [("0", "8.9"), ("1", "12.0"), ("2", "12.1"), ("3", "10.0"), ("4", " 12.0\n")];
        assert_eq!(basalt_cards(&cards), ["1", "4"]);
        assert!(basalt_cards(&[("0", "8.6")]).is_empty());
    }
}

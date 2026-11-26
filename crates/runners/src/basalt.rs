//! Basalt (github.com/jesdga95/basalt, MIT): a Strata fork rebuilt for
//! Blackwell (sm_120) that runs Inkling 2 Mini from the official NVFP4
//! release on the FP4 tensor cores, with a DSpark drafter whose every draft
//! the model checks (the answer is plain decoding's). Measured by
//! llama.master 2026-11-25 on one RTX PRO 4000 Blackwell, its prose / code
//! bench prompts: 126.5 / 166.9 tok/s, against Strata's 48.9 / 43.4 and
//! llama.cpp's 35.7 / 27.4 (Q4_K_M). aipro runs llama.master's Basalt build
//! in place, from the pack that build downloaded and verified. A file in,
//! argv out.

use std::sync::LazyLock;

use regex::Regex;

/// The pack: the official weights (experts bit for bit, dense Q8_0).
pub const BASALT_PACK: &str = "Inkling-2-Mini-NVFP4-MX8.basalt";

/// An official Inkling 2 Mini GGUF names the model Basalt runs. A fine-tune
/// (`-Uncensored-`, `-Heretic-`) is other weights: running the original in
/// its place would be a silent swap.
static INKLING: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i-u)^Inkling-2-Mini-(?:UD-)?(?:I?Q\d\w*|BF16|F16|F32|MXFP\d\w*|NVFP4\w*)(?:-\d{5}-of-\d{5})?\.gguf$")
        .unwrap()
});

pub fn basalt_model(path: &str) -> bool {
    INKLING.is_match(path.rsplit('/').next().unwrap_or(""))
}

/// The compute capability Basalt's kernels are built for (sm_120: RTX 50,
/// RTX PRO Blackwell), as nvidia-smi's `compute_cap` prints it. Its FP4 MMA
/// is arch-specific: neither Hopper/B200 (9.0, 10.0) nor, unverified, GB10 (12.1).
const BASALT_CC: &str = "12.0";

/// The cards Basalt runs on, of `cards` (nvidia-smi number, `compute_cap`),
/// in order. Empty: run the model with llama.cpp. For the I/O layer's runner
/// choice and card filter; `basalt_model` alone ignores the card.
pub fn basalt_cards<'a>(cards: &[(&'a str, &str)]) -> Vec<&'a str> {
    cards.iter().filter(|c| c.1.trim() == BASALT_CC).map(|c| c.0).collect()
}

/// 64K, as for the coding/reasoning defaults: the cache (fp16, 36 KiB a
/// token) and every expert fit one 24 GB card there.
pub const BASALT_CTX: u64 = 65_536;

/// One card at BASALT_CTX: 16.0 GiB of weights (its `loaded` line), 2.25
/// GiB of cache, graphs and its 700 MiB scratch. With less free it moves
/// experts to RAM — it runs, slower — so the referee asks for all of it.
pub const BASALT_NEED_B: u64 = 20 << 30;

/// Basalt's own floor for graphs and scratch, on top of the user's reserve.
const SCRATCH_MIB: u64 = 700;

/// `basalt serve PACK` and the flags its server passes to the engine. `gpu`:
/// nvidia-smi number; `reserve_b`: the user's reserve on that card.
pub fn basalt_args(pack: &str, gpu: &str, reserve_b: u64, port: u16) -> Vec<String> {
    let reserve = SCRATCH_MIB + ((reserve_b + (1 << 19)) >> 20);
    [
        "serve",
        pack,
        "--gpu",
        gpu,
        "--kv",
        "fp16", // exact; never the lossy route/expert-dropping flags
        "--max-context",
        &BASALT_CTX.to_string(),
        "--vram-reserve-mib",
        &reserve.to_string(),
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
    ]
    .map(String::from)
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    // llama-plan.test.ts
    #[test]
    fn official_inkling_2_mini_files_only_one_card_exact_cache() {
        let lm = "/m/lmstudio/Inkling-2-Mini-GGUF";
        assert!(basalt_model(&format!("{lm}/Inkling-2-Mini-Q4_K_M.gguf")));
        assert!(basalt_model(&format!("{lm}/Inkling-2-Mini-UD-Q8_K_XL.gguf")));
        // a fine-tune is other weights: never swapped for the original
        assert!(!basalt_model(&format!("{lm}/Inkling-2-Mini-Heretic-Q4_K_M.gguf")));
        assert!(!basalt_model("/m/Qwen3.8-27B-UD-Q4_K_XL.gguf"));
        let a = basalt_args("/b/p.basalt", "1", 4 << 30, 9);
        assert_eq!(a[..2], ["serve", "/b/p.basalt"]);
        let at = |f: &str| a[a.iter().position(|x| x == f).unwrap() + 1].as_str();
        assert_eq!(
            [at("--gpu"), at("--kv"), at("--max-context"), at("--vram-reserve-mib"), at("--port")],
            ["1", "fp16", "65536", "4796", "9"] // its 700 MiB scratch + the user's reserve
        );
        assert!(!a.iter().any(|x| x == "--gpu-mode")); // one card: no split
    }

    #[test]
    fn shards_case_and_formats() {
        for f in [
            "Inkling-2-Mini-Q4_K_M-00001-of-00002.gguf",
            "inkling-2-mini-bf16.gguf",
            "Inkling-2-Mini-NVFP4.gguf",
            "Inkling-2-Mini-MXFP4_MOE.gguf",
            "Inkling-2-Mini-IQ2_XXS.gguf",
        ] {
            assert!(basalt_model(f), "{f}");
        }
        for f in [
            "Inkling-2-Mini-Q4_K_M-1-of-2.gguf",
            "Inkling-2-Mini-Q4_K_M.gguf.part",
            "Inkling-2-Mini-Uncensored-Q4_K_M.gguf",
            "Inkling-2-Max-Q4_K_M.gguf",
        ] {
            assert!(!basalt_model(f), "{f}");
        }
        // no reserve: the scratch alone; MiB rounded half up
        let reserve = |b| basalt_args("p", "0", b, 1)[9].clone();
        assert_eq!([reserve(0), reserve(1 << 19)], ["700", "701"]);
    }

    #[test]
    fn blackwell_cards_only() {
        let cards = [("0", "8.9"), ("1", "12.0"), ("2", "12.1"), ("3", "10.0"), ("4", " 12.0\n")];
        assert_eq!(basalt_cards(&cards), ["1", "4"]);
        assert!(basalt_cards(&[("0", "8.6")]).is_empty());
    }
}

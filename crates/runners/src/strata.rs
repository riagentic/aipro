//! Strata (github.com/Niko1221/Strata, MIT): a second engine for the
//! Qwen3.8-Flash-Next family — the most-used experts cached on the GPUs, the
//! rest in RAM, an MTP draft layer. Measured on two 24 GB cards with the same
//! UD-Q4_K_XL file: ~4× llama.cpp's generation rate, ~17× its prompt reading;
//! load ~2 min, one request at a time. aipro runs llama.master's Strata build
//! in place (its launcher: setup — a no-op once done — then the server).
//! A file in, Strata's arguments and needs out.

use std::sync::LazyLock;

use regex::Regex;

use crate::js_round;
use crate::llama_plan::Plan;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataModel {
    pub family: String,
    pub model: String,
    pub tag: String,
}

/// The files Strata has kernels for (setup.py's tables, as llama.master
/// checked them against Strata 0.2.10), by first shard: family, file, tag prefix.
static FILES: LazyLock<[(&str, Regex, &str); 6]> = LazyLock::new(|| {
    let re = |s: &str| Regex::new(s).unwrap();
    [
        ("qwen", re(r"^Qwen3\.8-Flash-Next-GSQ-RCO-(Q2_0|IQ2_XS|IQ3_XXS|IQ3_S)-00001-of-00002\.gguf$"), ""),
        ("coder", re(r"^Qwen3\.8-Flash-Next-GSQ-RCO-(IQ1_M)-00001-of-00002\.gguf$"), "coder-"),
        ("swift", re(r"^Swift-Qwen3\.8-Flash-Next-GSQ-RCO-(IQ2_XS|IQ3_S|IQ3_XXS)-00001-of-00002\.gguf$"), "swift-"),
        ("unsloth", re(r"^Qwen3\.8-Flash-Next-(UD-Q4_K_XL)-00001-of-00004\.gguf$"), "unsloth-"),
        ("unsloth", re(r"^Qwen3\.8-Flash-Next-(UD-IQ4_XS)-00001-of-00003\.gguf$"), "unsloth-"),
        ("unsloth", re(r"^Qwen3\.8-Flash-Next-(UD-Q5_K_XL|UD-Q6_K_XL|Q8_0)-00001-of-00006\.gguf$"), "unsloth-"),
    ]
});

/// The Strata model a GGUF is, or None when Strata cannot run it.
pub fn strata_model(path: &str) -> Option<StrataModel> {
    let name = path.rsplit('/').next().unwrap_or("");
    FILES.iter().find_map(|(family, re, prefix)| {
        let m = &re.captures(name)?[1];
        Some(StrataModel { family: (*family).into(), model: m.into(), tag: format!("{prefix}{m}").to_lowercase() })
    })
}

/// The contexts Strata is tuned for: the asked one rounds DOWN (every GB of
/// KV cache is a GB less of cached experts).
const CONTEXTS: [u64; 6] = [8192, 32768, 65536, 131072, 204800, 262144];
pub fn strata_context(ctx: u64) -> u64 {
    CONTEXTS.into_iter().rfind(|&c| c <= ctx).unwrap_or(CONTEXTS[0])
}

/// Strata's own floor for the per-card reserve.
const RESERVE_FLOOR_MIB: u64 = 700;
/// One reserve for every card (Strata takes one number): the largest.
pub fn strata_reserve_mib(reserves_b: &[u64]) -> u64 {
    reserves_b.iter().map(|b| (b + (1 << 19)) >> 20).fold(RESERVE_FLOOR_MIB, u64::max)
}

/// Share of the file Strata copies into RAM (measured on UD-Q4_K_XL:
/// 111.3 GB on disk, 82.7 GB resident).
pub const RAM_SHARE: f64 = 0.75;
/// Least GPU room worth a Strata load (its expert cache lives there); a
/// judgement, not a measurement.
pub const MIN_VRAM_B: u64 = 16 << 30;
/// A card with less free is left out: Strata would fail on it (another
/// program holds it), not run slower.
pub const MIN_CARD_B: u64 = 4 << 30;

/// What a Strata model holds to run: the share it copies into RAM, plus the
/// least VRAM its expert cache lives in (it streams the rest).
pub fn strata_need_b(file_b: u64) -> u64 {
    js_round(file_b as f64 * RAM_SHARE + MIN_VRAM_B as f64) as u64
}

/// Strata's placement: it fills every card to the reserve, keeps a share of
/// the file in RAM — None when the GPUs or RAM have too little.
pub fn strata_plan(free: &[u64], ram_b: u64, file_b: u64) -> Option<Plan> {
    let cards: Vec<u64> = free.iter().map(|&f| if f >= MIN_CARD_B { f } else { 0 }).collect();
    let ram = js_round(file_b as f64 * RAM_SHARE) as u64;
    if cards.iter().sum::<u64>() < MIN_VRAM_B || ram_b < ram {
        return None;
    }
    Some(Plan { ngl: 0, n_cpu_moe: 0, split: vec![], vram_b: cards, ram_b: ram, hybrid: true })
}

/// The launcher's arguments: the config tag, then setup.py's. `path`: the
/// first shard; `gpus`: nvidia-smi numbers, the cards with room.
pub fn strata_args(
    path: &str,
    model: &StrataModel,
    ctx: u64,
    reserve_mib: u64,
    gpus: &[&str],
    port: u16,
) -> Vec<String> {
    // JS `slice(0, lastIndexOf("/"))`: no "/" drops the last character.
    let dir = match path.rfind('/') {
        Some(i) => &path[..i],
        None => &path[..path.char_indices().last().map_or(0, |(i, _)| i)],
    };
    let mut a: Vec<String> = vec![
        model.tag.clone(),
        "--family".into(),
        model.family.clone(),
        "--model".into(),
        model.model.clone(),
        "--gguf-dir".into(),
        dir.into(),
    ];
    if gpus.len() > 1 {
        a.extend(["--gpus".into(), gpus.join(",")]);
    } else {
        a.extend(["--gpu".into(), gpus.first().unwrap_or(&"0").to_string()]);
    }
    a.extend(
        [
            "--context",
            &strata_context(ctx).to_string(),
            "--vram-reserve-mib",
            &reserve_mib.to_string(),
            // aipro's text tasks send no images: no encoder fetched, ~1.4 GB
            // of VRAM left to the experts
            "--vision",
            "no",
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

    const DIR: &str = "/m/Qwen3.8-Flash-Next-GGUF";
    const G: u64 = 1 << 30;

    fn after<'a>(a: &'a [String], f: &str) -> &'a str {
        &a[a.iter().position(|x| x == f).unwrap() + 1]
    }

    // llama-plan.test.ts
    #[test]
    fn its_files_only_context_rounded_down_one_reserve() {
        let m = strata_model(&format!("{DIR}/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf")).unwrap();
        assert_eq!(
            m,
            StrataModel { family: "unsloth".into(), model: "UD-Q4_K_XL".into(), tag: "unsloth-ud-q4_k_xl".into() }
        );
        assert_eq!(strata_model(&format!("{DIR}/Qwen3.8-Flash-Next-Q4_K_M-00001-of-00004.gguf")), None);
        assert_eq!(strata_model("/m/Qwen3.8-27B-UD-Q4_K_XL.gguf"), None);
        assert_eq!([strata_context(16384), strata_context(65536), strata_context(1)], [8192, 65536, 8192]);
        assert_eq!(strata_reserve_mib(&[4 * G, 0]), 4096);
        assert_eq!(strata_reserve_mib(&[0]), 700);
        let path = format!("{DIR}/x.gguf");
        let args = strata_args(&path, &m, 65536, 4096, &["0", "1"], 9);
        assert_eq!(args[..5], ["unsloth-ud-q4_k_xl", "--family", "unsloth", "--model", "UD-Q4_K_XL"]);
        assert_eq!(after(&args, "--gguf-dir"), DIR);
        assert_eq!(after(&args, "--gpus"), "0,1");
        let one = strata_args(&path, &m, 8192, 700, &["0"], 9);
        assert_eq!(after(&one, "--gpu"), "0");
        assert_eq!(after(&one, "--vision"), "no"); // text only
        let q8 = strata_model(&format!("{DIR}/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf"));
        assert_eq!(q8.unwrap().tag, "unsloth-q8_0");
        // its need: the share in RAM plus the least expert cache in VRAM — not
        // the whole 111 GB file on the cards
        assert_eq!(strata_need_b(111_334_654_784), 100_680_860_272);
    }

    // llama-plan.test.ts
    #[test]
    fn fills_the_gpus_a_share_of_the_file_in_ram_or_nothing() {
        let p = strata_plan(&[20 * G, 18 * G], 100 * G, 100 * G).unwrap();
        assert_eq!((p.vram_b, p.ram_b, p.hybrid), (vec![20 * G, 18 * G], 75 * G, true));
        assert_eq!(strata_plan(&[20 * G], 70 * G, 100 * G), None); // RAM short
        assert_eq!(strata_plan(&[8 * G, 4 * G], 100 * G, 100 * G), None); // GPUs short
        // a card another program holds is left out
        assert_eq!(strata_plan(&[20 * G, G], 100 * G, 100 * G).unwrap().vram_b, [20 * G, 0]);
    }

    #[test]
    fn context_and_reserve_rules() {
        // every tuned size is its own answer; past the largest: the largest
        assert_eq!(CONTEXTS.map(strata_context), CONTEXTS);
        assert_eq!([strata_context(65535), strata_context(1 << 20)], [32768, 262144]);
        // MiB rounded half up; the largest card's reserve wins
        assert_eq!(strata_reserve_mib(&[(1000 << 20) + (1 << 19), 800 << 20]), 1001);
        assert_eq!(strata_reserve_mib(&[]), 700);
        // the families' tags and the args' fixed tail
        let tag = |f: &str| strata_model(f).unwrap().tag;
        assert_eq!(tag("Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"), "iq3_s");
        assert_eq!(tag("Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf"), "coder-iq1_m");
        assert_eq!(tag("Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf"), "swift-iq2_xs");
        assert_eq!(strata_model("Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf"), None); // first shard only
        let m = strata_model("/d/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf").unwrap();
        let a = strata_args("/d/f.gguf", &m, 100_000, 900, &[], 7);
        assert_eq!(
            a[7..],
            [
                "--gpu",
                "0",
                "--context",
                "65536",
                "--vram-reserve-mib",
                "900",
                "--vision",
                "no",
                "--host",
                "127.0.0.1",
                "--port",
                "7"
            ]
        );
    }
}

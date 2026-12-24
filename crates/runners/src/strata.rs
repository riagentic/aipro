//! Strata (github.com/Niko1221/Strata, MIT): a second engine for the
//! Qwen3.8-Flash-Next family — the most-used experts cached on the GPUs, the
//! rest in RAM, an MTP draft layer — and the newer families its setup knows
//! (Qwen3.6-35B-A3B / Ornith-1.5, Gyro, Inkling 2 Mini, ...). Measured on
//! two 24 GB cards with the same UD-Q4_K_XL file: ~4× llama.cpp's generation
//! rate, ~17× its prompt reading; load ~2 min, one request at a time. aipro
//! runs llama.master's Strata build in place (its launcher: setup — a no-op
//! once done — then the server). A file in, Strata's arguments and needs out.

use std::sync::LazyLock;

use regex::Regex;

use crate::js_round;
use crate::llama_plan::Plan;

/// The Strata model a file stands for. Keep the three parsed fields as they
/// always were; the table's extra facts (one card, RAM share, pack, ...) are
/// looked up by family/model in the helpers below.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataModel {
    pub family: String,
    pub model: String,
    pub tag: String,
}

type Known = (&'static str, Regex, &'static str, Option<&'static str>);

/// The files Strata has kernels for (setup.py's tables, as llama.master
/// checked them against Strata 0.2.42), by first shard: family, file, tag
/// prefix, fixed model id.
static FILES: LazyLock<[Known; 14]> = LazyLock::new(|| {
    let re = |s: &str| Regex::new(s).unwrap();
    [
        ("qwen", re(r"^Qwen3\.8-Flash-Next-GSQ-RCO-(Q2_0|IQ2_XS|IQ3_XXS|IQ3_S)-00001-of-00002\.gguf$"), "", None),
        ("coder", re(r"^Qwen3\.8-Flash-Next-GSQ-RCO-(IQ1_M)-00001-of-00002\.gguf$"), "coder-", None),
        (
            "swift",
            re(r"^Swift-Qwen3\.8-Flash-Next-GSQ-RCO-(IQ2_XS|IQ3_S|IQ3_XXS)-00001-of-00002\.gguf$"),
            "swift-",
            None,
        ),
        ("unsloth", re(r"^Qwen3\.8-Flash-Next-(UD-Q4_K_XL)-00001-of-00004\.gguf$"), "unsloth-", None),
        ("unsloth", re(r"^Qwen3\.8-Flash-Next-(UD-IQ4_XS)-00001-of-0000(3|4)\.gguf$"), "unsloth-", None),
        ("unsloth", re(r"^Qwen3\.8-Flash-Next-(UD-Q5_K_XL|UD-Q6_K_XL|Q8_0)-00001-of-00006\.gguf$"), "unsloth-", None),
        ("unsloth", re(r"^Qwen3\.8-Flash-Next-(UD-IQ1_M|UD-Q2_0|UD-IQ2_XS)-00001-of-00003\.gguf$"), "unsloth-", None),
        (
            "unsloth",
            re(r"^Qwen3\.8-Flash-Next-(UD-Q2_K_XL|UD-IQ3_XXS|UD-Q3_K_XL)-00001-of-00004\.gguf$"),
            "unsloth-",
            None,
        ),
        ("qwen36", re(r"^Qwen3\.6-35B-A3B-(UD-Q4_K_XL|UD-Q6_K_XL|Q8_0)\.gguf$"), "qwen36-", None),
        ("ornith", re(r"^Ornith-1\.5-35B-(Q4_K_M|Q5_K_M|Q6_K|Q8_0)\.gguf$"), "ornith-1.5-35b-a3b-", None),
        ("gyro", re(r"^Qwen3\.8-Flash-Next-(Gyro-S)-TQ1_0\.gguf$"), "gyro-", None),
        ("gyro", re(r"^Qwen3\.8-Flash-Next-(Gyro-M)-TQ2_0\.gguf$"), "gyro-", None),
        (
            "inkling-2-mini",
            re(
                r"^Inkling-2-Mini-(UD-Q8_K_XL|UD-Q4_K_XL|UD-Q4_K_M|UD-IQ4_XS|UD-Q3_K_XL|UD-IQ3_XXS|UD-Q2_K_XL|UD-IQ2_XXS|UD-IQ1_M|UD-IQ1_S)\.gguf$",
            ),
            "inkling-2-mini-",
            None,
        ),
        ("inkling-2-mini", re(r"^Inkling-2-Mini-(SQv2-20|SQ-20|SQ-15|SQ-10)\.strata$"), "inkling-2-mini-", None),
    ]
});

/// Inkling-2-Mini's whole footprint per build (setup's `inkling_fit.BUILDS`,
/// Strata 0.2.42): VRAM and RAM together are the file, nothing more.
const INKLING_GB: &[(&str, f64)] = &[
    ("UD-Q8_K_XL", 22.87),
    ("UD-Q4_K_XL", 17.63),
    ("UD-Q4_K_M", 16.61),
    ("UD-IQ4_XS", 15.73),
    ("UD-Q3_K_XL", 13.63),
    ("UD-IQ3_XXS", 11.66),
    ("UD-Q2_K_XL", 9.14),
    ("UD-IQ2_XXS", 8.49),
    ("UD-IQ1_M", 8.02),
    ("UD-IQ1_S", 7.76),
    ("SQ-20", 19.35),
    ("SQ-15", 14.35),
    ("SQ-10", 10.47),
];

/// `Inkling-2-Mini-<quant>.gguf` (an official quantisation label, not a
/// fine-tune): Strata runs its own SQ-20 pack for a file it does not pin.
static INKLING_GGUF: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i-u)^Inkling-2-Mini-(I?Q[0-9][A-Za-z0-9_.]*|BF16|F16|F32)\.gguf$").unwrap());

fn inkling_gb(model: &str) -> Option<f64> {
    INKLING_GB.iter().find(|(n, _)| *n == model).map(|(_, g)| *g)
}

/// The Strata model a GGUF or `.strata` file is, or None when Strata cannot
/// run it.
pub fn strata_model(path: &str) -> Option<StrataModel> {
    let name = path.rsplit('/').next().unwrap_or("");
    for (family, re, prefix, fixed) in FILES.iter() {
        if let Some(c) = re.captures(name) {
            let mut model = fixed.map(String::from).or_else(|| c.get(1).map(|m| m.as_str().to_string()))?;
            if *family == "inkling-2-mini" && model == "SQv2-20" {
                model = "SQ-20".into();
            }
            return Some(StrataModel {
                family: (*family).into(),
                model: model.clone(),
                tag: format!("{prefix}{model}").to_lowercase(),
            });
        }
    }
    // Any other official Inkling quantisation runs Strata's own SQ-20 pack;
    // a fine-tune is other weights and a UD file of an unpinned size is refused.
    let lower = name.to_lowercase();
    if !lower.starts_with("inkling-2-mini-ud-") && INKLING_GGUF.is_match(name) {
        return Some(StrataModel {
            family: "inkling-2-mini".into(),
            model: "SQ-20".into(),
            tag: "inkling-2-mini-sq-20".into(),
        });
    }
    None
}

/// The family in words, when the file name does not say it.
pub fn strata_title(m: &StrataModel) -> Option<&'static str> {
    match m.family.as_str() {
        "qwen36" => Some("Qwen3.6-35B-A3B"),
        "ornith" => Some("Ornith-1.5-35B-A3B"),
        "gyro" => Some("Qwen3.8-Flash-Next (Gyro)"),
        "inkling-2-mini" => Some("Inkling 2 Mini"),
        _ => None,
    }
}

/// Strata's path for this family runs on one card.
pub fn strata_one_card(m: &StrataModel) -> bool {
    matches!(m.family.as_str(), "qwen36" | "ornith" | "inkling-2-mini")
}

/// Share of the file kept in host RAM; absent = the measured 0.75.
pub fn strata_ram_share(m: &StrataModel) -> f64 {
    match m.family.as_str() {
        "qwen36" | "ornith" => 0.9,
        _ => 0.75,
    }
}

/// Total weights memory (VRAM + RAM) for a family whose file says so.
pub fn strata_mem_total_gb(m: &StrataModel) -> Option<f64> {
    match m.family.as_str() {
        "gyro" if m.model == "Gyro-S" => Some(27.6),
        "gyro" if m.model == "Gyro-M" => Some(35.0),
        "inkling-2-mini" => inkling_gb(&m.model),
        _ => None,
    }
}

/// The RAM below which Strata's low-RAM budget cannot run this file.
pub fn strata_ram_floor_gb(m: &StrataModel) -> Option<f64> {
    match (m.family.as_str(), m.model.as_str()) {
        (
            "unsloth",
            "UD-Q4_K_XL" | "UD-IQ4_XS" | "UD-IQ1_M" | "UD-Q2_0" | "UD-IQ2_XS" | "UD-Q2_K_XL" | "UD-IQ3_XXS"
            | "UD-Q3_K_XL",
        ) => Some(48.0),
        ("unsloth", "UD-Q5_K_XL") => Some(108.0),
        ("unsloth", "UD-Q6_K_XL") => Some(118.0),
        ("unsloth", "Q8_0") => Some(136.0),
        _ => None,
    }
}

/// Trained context when this family's path has no rope scaling.
pub fn strata_max_context(m: &StrataModel) -> Option<u64> {
    match m.family.as_str() {
        "qwen36" | "ornith" | "inkling-2-mini" => Some(262_144),
        _ => None,
    }
}

/// Strata's own pack, which setup DOWNLOADS (no `--gguf-dir`).
pub fn strata_pack_gb(m: &StrataModel) -> Option<f64> {
    if m.family != "inkling-2-mini" {
        return None;
    }
    // The pinned SQ-20/SQ-15/SQ-10 builds are packs; UD files are read in place.
    match m.model.as_str() {
        "SQ-20" => Some(19.35),
        "SQ-15" => Some(14.35),
        "SQ-10" => Some(10.47),
        _ => None,
    }
}

/// The contexts Strata's setup offers. Every GB of KV cache is a GB less of
/// cached experts, so the request is rounded DOWN to a step it was measured
/// at. Past 262,144 the Flash-Next path adds rope scaling; Qwen3.6's own path
/// has no rope scaling yet (`maxContext`).
pub const DEFAULT_CONTEXTS: [u64; 8] = [8192, 32768, 65536, 131072, 204800, 262144, 393216, 524288];
const INKLING_CONTEXTS: [u64; 5] = [8192, 32768, 65536, 131072, 262144];

/// The steps this model's Strata path can actually take.
pub fn strata_contexts(m: &StrataModel) -> Vec<u64> {
    if m.family == "inkling-2-mini" {
        return INKLING_CONTEXTS.to_vec();
    }
    match strata_max_context(m) {
        Some(max) => DEFAULT_CONTEXTS.iter().copied().filter(|&c| c <= max).collect(),
        None => DEFAULT_CONTEXTS.to_vec(),
    }
}

/// The context a model gets: the asked one rounded down to a step it was
/// tuned for.
pub fn strata_context_for(m: &StrataModel, ctx: u64) -> u64 {
    let list = strata_contexts(m);
    list.iter().copied().rfind(|&c| c <= ctx).unwrap_or(list[0])
}

/// The contexts Strata is tuned for (the Flash-Next/default steps).
pub fn strata_context(ctx: u64) -> u64 {
    DEFAULT_CONTEXTS.iter().copied().rfind(|&c| c <= ctx).unwrap_or(DEFAULT_CONTEXTS[0])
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

/// Like [`strata_need_b`], with the model's own RAM share / total weights.
pub fn strata_need_b_for(m: &StrataModel, file_b: u64) -> u64 {
    if let Some(total_gb) = strata_mem_total_gb(m) {
        return (total_gb * 1e9) as u64;
    }
    let share = strata_ram_share(m);
    let ram = js_round(file_b as f64 * share) as u64;
    if strata_one_card(m) { ram.saturating_add(MIN_CARD_B) } else { ram.saturating_add(MIN_VRAM_B) }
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

/// [`strata_plan`] with the family's own rules: one-card paths pick the
/// roomiest card, the RAM share / total footprint / low-RAM floor apply.
pub fn strata_plan_for(m: &StrataModel, free: &[u64], ram_b: u64, file_b: u64) -> Option<Plan> {
    let mut cards: Vec<u64> = free.iter().map(|&f| if f >= MIN_CARD_B { f } else { 0 }).collect();
    if strata_one_card(m) {
        let best = cards.iter().enumerate().fold(None, |best: Option<(usize, u64)>, (i, &f)| match best {
            Some((_, bf)) if bf >= f => best,
            _ => Some((i, f)),
        });
        let best = best?.0;
        cards = cards.iter().enumerate().map(|(i, &f)| if i == best { f } else { 0 }).collect();
    } else if cards.iter().sum::<u64>() < MIN_VRAM_B {
        return None;
    }
    let vram_taken: u64 = cards.iter().sum();
    let (ram, floor_b) = if let Some(total_gb) = strata_mem_total_gb(m) {
        let total = (total_gb * 1e9) as u64;
        (total.saturating_sub(vram_taken), 0)
    } else {
        let ram = js_round(file_b as f64 * strata_ram_share(m)) as u64;
        let floor = strata_ram_floor_gb(m).map_or(0, |gb| (gb * 1e9) as u64);
        (ram, floor)
    };
    let required = if floor_b > 0 { ram.min(floor_b) } else { ram };
    (ram_b >= required).then_some(Plan { ngl: 0, n_cpu_moe: 0, split: vec![], vram_b: cards, ram_b: ram, hybrid: true })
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
    let mut a: Vec<String> =
        vec![model.tag.clone(), "--family".into(), model.family.clone(), "--model".into(), model.model.clone()];
    if strata_pack_gb(model).is_none() {
        a.extend(["--gguf-dir".into(), dir.into()]);
    }
    // setup.py: `--gpus` takes two or more cards; one card is `--gpu N`, and
    // a one-card family takes one even when more cards are on the machine.
    if strata_one_card(model) || gpus.len() <= 1 {
        a.extend(["--gpu".into(), gpus.first().unwrap_or(&"0").to_string()]);
    } else {
        a.extend(["--gpus".into(), gpus.join(",")]);
    }
    a.extend(
        [
            "--context",
            &strata_context_for(model, ctx).to_string(),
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
    const Q36: &str = "/m/qwen/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf";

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
        // Flash-Next reaches 384K and 512K with rope scaling.
        assert_eq!(strata_context(1_048_576), 524_288);
        assert_eq!(strata_ram_floor_gb(&m), Some(48.0));
    }

    #[test]
    fn newer_families_and_their_rules() {
        let q36 = strata_model(Q36).unwrap();
        assert_eq!(
            q36,
            StrataModel { family: "qwen36".into(), model: "UD-Q4_K_XL".into(), tag: "qwen36-ud-q4_k_xl".into() }
        );
        assert_eq!(strata_title(&q36), Some("Qwen3.6-35B-A3B"));
        assert!(strata_one_card(&q36));
        assert_eq!(strata_ram_share(&q36), 0.9);
        assert_eq!(strata_context_for(&q36, 1_048_576), 262_144);
        assert_eq!(strata_context_for(&q36, 204_800), 204_800);
        // Gyro is VRAM + RAM together.
        let gs = strata_model("/m/Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf").unwrap();
        assert_eq!((gs.family.as_str(), gs.model.as_str(), gs.tag.as_str()), ("gyro", "Gyro-S", "gyro-gyro-s"));
        assert_eq!(strata_mem_total_gb(&gs), Some(27.6));
        assert_eq!(strata_title(&gs), Some("Qwen3.8-Flash-Next (Gyro)"));
        // Inkling: Unsloth files read in place, any other official quant runs
        // the SQ-20 pack (no --gguf-dir), and a fine-tune is not a Strata file.
        let ud = strata_model("/m/Inkling-2-Mini-UD-Q4_K_XL.gguf").unwrap();
        assert_eq!(
            ud,
            StrataModel {
                family: "inkling-2-mini".into(),
                model: "UD-Q4_K_XL".into(),
                tag: "inkling-2-mini-ud-q4_k_xl".into()
            }
        );
        assert_eq!((strata_one_card(&ud), strata_pack_gb(&ud), strata_mem_total_gb(&ud)), (true, None, Some(17.63)));
        let q4 = strata_model("/opt/lmstudio/Inkling-2-Mini-Q4_K_M.gguf").unwrap();
        assert_eq!((q4.model.as_str(), q4.tag.as_str()), ("SQ-20", "inkling-2-mini-sq-20"));
        assert_eq!((strata_pack_gb(&q4), strata_mem_total_gb(&q4)), (Some(19.35), Some(19.35)));
        assert_eq!(strata_model("Inkling-2-Mini-Uncensored-Q4_K_M.gguf"), None);
        assert_eq!(strata_model("Inkling-2-Mini-mmproj-F16.gguf"), None);
        assert_eq!(strata_context_for(&q4, 1_048_576), 262_144);
        assert_eq!(strata_context_for(&q4, 204_800), 131_072);
        let a = strata_args("/m/Inkling-2-Mini-Q4_K_M.gguf", &q4, 32768, 8192, &["1"], 9);
        assert!(!a.iter().any(|x| x == "--gguf-dir"));
        assert_eq!(after(&a, "--gpu"), "1");
        assert!(!a.iter().any(|x| x == "--gpus"));
        // Ornith is the same engine path as Qwen3.6.
        let or = strata_model("/m/Ornith-1.5-35B-Q4_K_M.gguf").unwrap();
        assert_eq!((or.family.as_str(), or.tag.as_str()), ("ornith", "ornith-1.5-35b-a3b-q4_k_m"));
        assert!(strata_one_card(&or));
        assert_eq!(strata_context_for(&or, 1_048_576), 262_144);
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
        // model-aware: one card picks the roomiest; low-RAM floor lets a
        // smaller RAM budget through.
        let q36 = strata_model(Q36).unwrap();
        let p = strata_plan_for(&q36, &[20 * G, 5 * G], 25 * G, 22 * G).unwrap();
        assert_eq!(p.vram_b, vec![20 * G, 0]);
        assert!(strata_plan_for(&q36, &[20 * G, 5 * G], 10 * G, 22 * G).is_none());
        let unsloth = strata_model(&format!("{DIR}/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf")).unwrap();
        assert!(strata_plan_for(&unsloth, &[20 * G, 18 * G], 50 * G, 100 * G).is_some()); // 48 GB floor
        assert!(strata_plan_for(&unsloth, &[20 * G, 18 * G], 40 * G, 100 * G).is_none());
    }

    #[test]
    fn context_and_reserve_rules() {
        // every tuned size is its own answer; past the largest: the largest
        assert_eq!(DEFAULT_CONTEXTS.map(strata_context), DEFAULT_CONTEXTS);
        assert_eq!([strata_context(65535), strata_context(1 << 20)], [32768, 524_288]);
        // MiB rounded half up; the largest card's reserve wins
        assert_eq!(strata_reserve_mib(&[(1000 << 20) + (1 << 19), 800 << 20]), 1001);
        assert_eq!(strata_reserve_mib(&[]), 700);
        // the families' tags and the args' fixed tail
        let tag = |f: &str| strata_model(f).unwrap().tag;
        assert_eq!(tag("Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"), "iq3_s");
        assert_eq!(tag("Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf"), "coder-iq1_m");
        assert_eq!(tag("Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf"), "swift-iq2_xs");
        assert_eq!(tag("Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"), "swift-iq3_s");
        assert_eq!(strata_model("Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf"), None); // first shard only
        // v3.1 Unsloth sets (Strata 0.2.42): their own shard counts.
        assert_eq!(tag("Qwen3.8-Flash-Next-UD-IQ1_M-00001-of-00003.gguf"), "unsloth-ud-iq1_m");
        assert_eq!(tag("Qwen3.8-Flash-Next-UD-Q2_0-00001-of-00003.gguf"), "unsloth-ud-q2_0");
        assert_eq!(tag("Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00004.gguf"), "unsloth-ud-q2_k_xl");
        assert_eq!(tag("Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf"), "unsloth-ud-iq4_xs");
        assert_eq!(strata_model("Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf"), None, "wrong shard count");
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

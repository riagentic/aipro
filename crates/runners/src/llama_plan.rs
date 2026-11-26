//! Where a llama.cpp model's layers go, from its header (`gguf`), and what
//! to change when a load still runs out of memory.
//!
//! llama.cpp's rules this mirrors (lessons from llama-master):
//! - `-ngl K`: the LAST K layers go to the GPUs (K > layers: the head too).
//! - `--n-cpu-moe N`: the routed experts of the FIRST N layers stay in RAM —
//!   they are most of a MoE model's bytes and least of its speed.
//! - `-ts a,b`: offloaded layers are cut between GPUs BY COUNT, not bytes: so
//!   layers are packed by their real sizes here and the split is handed over
//!   as counts (else a MoE plan with its experts at the end overfills the
//!   last card).
//!
//! Every layer's KV cache sits beside it. Each GPU also keeps [`GPU_HEAD_B`]
//! for compute buffers. Estimates are the opening bid; the retry ladder
//! below has the last word, and what worked is remembered (pool.fits).
//! Byte sums saturate: `u64::MAX` plays JS's `Infinity`.

use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::gguf::Layout;
use crate::hw::GB;

/// `-np`: requests served at once.
pub const PARALLEL: u64 = 4;
const UBATCH: u64 = 512;
/// Per GPU: compute buffers and CUDA's own pool.
pub const GPU_HEAD_B: u64 = GB * 3 / 2;

#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// Layers on the GPUs; > n_layer: all of them and the head.
    pub ngl: usize,
    /// First layers whose routed experts stay in RAM.
    pub n_cpu_moe: usize,
    /// Layers per GPU, in the order given (`-ts`).
    pub split: Vec<usize>,
    /// What each GPU holds.
    pub vram_b: Vec<u64>,
    /// What stays in RAM.
    pub ram_b: u64,
    pub hybrid: bool,
}

fn sum<'a>(a: impl IntoIterator<Item = &'a u64>) -> u64 {
    a.into_iter().fold(0, |x, y| x.saturating_add(*y))
}

/// KV cache of layer `i` at `ctx` tokens (a sliding window holds less).
pub fn kv_b(l: &Layout, i: usize, ctx: u64) -> u64 {
    let w = l.window[i];
    l.kv_tok_b[i].saturating_mul(if w > 0 { ctx.min(w * PARALLEL + UBATCH) } else { ctx })
}

/// All of it on the GPUs: weights, KV cache, buffers on the one card.
pub fn full_b(l: &Layout, ctx: u64) -> u64 {
    let layers: Vec<u64> = (0..l.n_layer).map(|i| sum(&[l.layer_b[i], l.expert_b[i], kv_b(l, i, ctx)])).collect();
    sum(&layers).saturating_add(l.out_b).saturating_add(GPU_HEAD_B)
}

/// Pack layer sizes, in order, into the GPUs' room, then the head (0: none)
/// on the card the last layer went to, or a later one. None: no fit.
fn pack(sizes: &[u64], head_b: u64, room: &[u64]) -> Option<(Vec<usize>, Vec<u64>)> {
    let mut split = vec![0; room.len()];
    let mut vram_b = vec![0u64; room.len()];
    let mut d = 0;
    let mut put = |s: u64, vram_b: &mut Vec<u64>| {
        while d < room.len() && vram_b[d].saturating_add(s) > room[d] {
            d += 1;
        }
        (d < room.len()).then(|| {
            vram_b[d] += s;
            d
        })
    };
    for &s in sizes {
        split[put(s, &mut vram_b)?] += 1;
    }
    if head_b > 0 {
        put(head_b, &mut vram_b)?;
    }
    Some((split, vram_b))
}

/// The fastest placement that fits: every layer on the GPUs; else routed
/// experts into RAM from the first layer on; else whole layers into RAM from
/// the first one (a dense model at a long context: a few). `room`: each GPU's
/// free memory after its reserve, in the order llama.cpp gets them (`-dev`).
/// `ram_b`: RAM free after a margin.
pub fn plan(l: &Layout, ctx: u64, room: &[u64], ram_b: u64) -> Option<Plan> {
    let cards: Vec<u64> = room.iter().map(|r| r.saturating_sub(GPU_HEAD_B)).collect();
    let kv: Vec<u64> = (0..l.n_layer).map(|i| kv_b(l, i, ctx)).collect();
    // `first` layers in RAM whole; routed experts of the first `n` in RAM too.
    let at = |first: usize, n: usize| -> Option<Plan> {
        let gpu: Vec<u64> =
            (first..l.n_layer).map(|i| sum(&[l.layer_b[i], kv[i], if i < n { 0 } else { l.expert_b[i] }])).collect();
        let head = if first == 0 { l.out_b } else { 0 };
        let p = pack(&gpu, head, &cards);
        let ram = sum(&[
            l.host_b,
            if first > 0 { l.out_b } else { 0 },
            sum(&l.layer_b[..first]),
            sum(&kv[..first]),
            sum(&l.expert_b[..first.max(n)]),
        ]);
        let (split, vram_b) = p.filter(|_| ram <= ram_b)?;
        Some(Plan {
            ngl: if first > 0 { l.n_layer - first } else { l.n_layer + 1 },
            n_cpu_moe: n,
            split,
            vram_b,
            ram_b: ram,
            hybrid: first > 0 || n > 0,
        })
    };
    let moe = if l.expert_layers > 0 { l.n_layer } else { 0 };
    (0..=moe).find_map(|n| at(0, n)).or_else(|| (1..l.n_layer).find_map(|first| at(first, moe)))
}

/// Whether the model fits `room` (each GPU, after its reserve) whole — no
/// part in RAM. Given the empty GPUs: no means hybrid is its normal mode.
pub fn fits_gpus(l: &Layout, ctx: u64, room: &[u64]) -> bool {
    plan(l, ctx, room, u64::MAX).is_some_and(|p| !p.hybrid)
}

/// llama-server flags for a plan, on CUDA devices `cuda` (same order).
pub fn plan_args(p: &Plan, cuda: &[&str]) -> Vec<String> {
    // Cards the plan left empty go: the head lands on the last card listed.
    let mut n = p.vram_b.len();
    while n > 1 && p.vram_b[n - 1] == 0 {
        n -= 1;
    }
    let used = &cuda[..n.min(cuda.len())];
    let mut a = vec![
        "-fit".into(),
        "off".into(), // the plan is explicit (llama.cpp's own fit crashed on DeepSeek-V4)
        "-ngl".into(),
        p.ngl.to_string(),
    ];
    if p.n_cpu_moe > 0 {
        a.extend(["--n-cpu-moe".into(), p.n_cpu_moe.to_string()]);
    }
    a.push("-dev".into());
    a.push(used.iter().map(|n| format!("CUDA{n}")).collect::<Vec<_>>().join(","));
    if used.len() > 1 {
        let ts = p.split[..used.len().min(p.split.len())].iter().map(usize::to_string);
        a.extend(["-ts".into(), ts.collect::<Vec<_>>().join(",")]);
    }
    a
}

/// How far a load is, 0–0.95 (the last step is the server answering): by
/// its measured load time when there is one, else by memory taken against
/// the plan — GPU growth, or the weights read into RAM.
pub fn load_pct(elapsed_ms: u64, known_ms: Option<u64>, gpu_b: u64, rss_b: u64, p: &Plan) -> f64 {
    let vram = sum(&p.vram_b) as f64;
    let share = match known_ms.filter(|&k| k > 0) {
        Some(k) => elapsed_ms as f64 / k as f64,
        None => {
            let all = vram + p.ram_b as f64;
            let gpu = if vram > 0.0 { gpu_b as f64 / vram } else { 0.0 };
            gpu.max(rss_b as f64 / if all > 0.0 { all } else { 1.0 })
        }
    };
    share.clamp(0.0, 0.95)
}

// ── when a load still runs out of memory ─────────────────────────────

/// What ran out: the model's own buffers, or what grows with the context
/// (KV cache, compute graph) — they have opposite answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Fault {
    Weights,
    Context,
}

static OOM: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i-u)out of memory|cudaMalloc failed|failed to allocate|unable to allocate").unwrap()
});
/// Read first: the KV cache fails through the same allocator as the
/// weights, and only these lines say whose buffer it was.
static CONTEXT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i-u)buffer for (?:kv|rs) cache|failed to initiali[sz]e the context|failed to create(?u:[^\n\r\x{2028}\x{2029}])?context|compute buffer|graph_reserve",
    )
    .unwrap()
});

pub fn fault_of(log: &[&str]) -> Option<Fault> {
    let text = log.join("\n");
    OOM.is_match(&text).then(|| if CONTEXT.is_match(&text) { Fault::Context } else { Fault::Weights })
}

/// What a model needed beyond its estimate, kept across loads (pool.fits).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Fit {
    pub ctx: u64,
    pub extra_b: u64,
}

pub const MIN_CTX: u64 = 4_096;
pub const MAX_TRIES: u32 = 6;
const STEP_B: u64 = 2 * GB;

/// The next try after `fault`, or None: nothing left to change. Weights:
/// plan as if every card had STEP_B less (more goes to RAM). Context: half
/// the context, down to MIN_CTX.
pub fn next_fit(fault: Fault, f: Fit) -> Option<Fit> {
    match fault {
        Fault::Weights => Some(Fit { extra_b: f.extra_b + STEP_B, ..f }),
        Fault::Context => (f.ctx > MIN_CTX).then(|| Fit { ctx: MIN_CTX.max(f.ctx / 512 * 256), ..f }),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn dense(n: usize, layer_gb: f64, kv_tok_b: u64) -> Layout {
        Layout {
            n_layer: n,
            ctx_train: 0,
            layer_b: vec![(layer_gb * GB as f64) as u64; n],
            expert_b: vec![0; n],
            out_b: GB,
            host_b: GB,
            kv_tok_b: vec![kv_tok_b; n],
            window: vec![0; n],
            expert_layers: 0,
        }
    }
    pub(crate) fn room(gb: &[u64]) -> Vec<u64> {
        gb.iter().map(|g| g * GB + GPU_HEAD_B).collect()
    }

    #[test]
    fn all_on_one_gpu_when_it_fits_split_by_layer_counts_when_not() {
        let one = plan(&dense(10, 1.0, 0), 4096, &room(&[12, 12]), 50 * GB).unwrap();
        assert_eq!((one.ngl, one.split.clone(), one.hybrid), (11, vec![10, 0], false));
        assert_eq!(plan_args(&one, &["1", "0"]), ["-fit", "off", "-ngl", "11", "-dev", "CUDA1"]);
        let two = plan(&dense(10, 2.0, 0), 4096, &room(&[12, 12]), 50 * GB).unwrap();
        assert_eq!((two.split.clone(), two.hybrid), (vec![6, 4], false)); // the head goes with the last card
        let a = plan_args(&two, &["1", "0"]);
        assert_eq!(a[a.len() - 4..], ["-dev", "CUDA1,CUDA0", "-ts", "6,4"]);
    }

    #[test]
    fn a_dense_model_past_the_gpus_keeps_its_first_layers_in_ram() {
        let p = plan(&dense(10, 2.0, 0), 4096, &room(&[12, 0]), 50 * GB).unwrap();
        assert_eq!((p.ngl, p.n_cpu_moe, p.split.clone(), p.hybrid), (6, 0, vec![6, 0], true));
        assert_eq!(p.ram_b, GB + GB + 4 * 2 * GB); // token table, head, 4 layers
        assert_eq!(plan(&dense(10, 2.0, 0), 4096, &room(&[12, 0]), 9 * GB), None); // RAM too small
    }

    #[test]
    fn a_moe_model_moves_experts_to_ram_before_whole_layers() {
        let moe = Layout { expert_b: vec![4 * GB; 4], expert_layers: 4, ..dense(4, 1.0, 0) };
        let p = plan(&moe, 4096, &room(&[12, 0]), 50 * GB).unwrap();
        assert_eq!((p.ngl, p.n_cpu_moe, p.hybrid), (5, 3, true)); // 21 GB → 10: 3 layers' experts in RAM
        assert_eq!(plan_args(&p, &["0"])[4..6], ["--n-cpu-moe", "3"]);
    }

    #[test]
    fn context_memory_counts_a_sliding_window_caps_it() {
        let l = dense(10, 1.0, 32 * 1024); // 32 KB a token per layer: 1 GB per layer at 32K
        assert_eq!(plan(&l, 32_768, &room(&[13]), 50 * GB).map(|p| p.hybrid), Some(true)); // 21 GB
        // windowed: 4,608 tokens a layer, not 32,768 — 12.4 GB
        let w = Layout { window: vec![1024; 10], ..l };
        assert_eq!(plan(&w, 32_768, &room(&[13]), 50 * GB).map(|p| p.hybrid), Some(false));
    }

    #[test]
    fn ladder_context_faults_halve_the_context_weight_faults_move_more_to_ram() {
        assert_eq!(fault_of(&["llama_init: loaded"]), None);
        assert_eq!(
            fault_of(&["alloc_tensor_range: failed to allocate CUDA1 buffer of size 36364237312"]),
            Some(Fault::Weights)
        );
        assert_eq!(
            fault_of(&[
                "alloc_tensor_range: failed to allocate CUDA0 buffer",
                "llama_init_from_model: failed to initialize the context: failed to allocate buffer for kv cache",
            ]),
            Some(Fault::Context)
        );
        let f = |ctx| Fit { ctx, extra_b: 0 };
        assert_eq!(next_fit(Fault::Weights, f(65_536)), Some(Fit { ctx: 65_536, extra_b: 2 * GB }));
        assert_eq!(next_fit(Fault::Context, f(65_536)).map(|f| f.ctx), Some(32_768));
        assert_eq!(next_fit(Fault::Context, f(6_000)).map(|f| f.ctx), Some(MIN_CTX));
        assert_eq!(next_fit(Fault::Context, f(MIN_CTX)), None);
        assert_eq!(serde_json::to_string(&f(1)).unwrap(), r#"{"ctx":1,"extraB":0}"#);
    }

    #[test]
    fn load_pct_by_the_last_loads_time_when_known_else_memory_against_the_plan() {
        let p = plan(&dense(10, 1.0, 0), 4096, &room(&[12]), 50 * GB).unwrap(); // 11 GB on the GPU
        assert_eq!(load_pct(30_000, Some(60_000), 0, 0, &p), 0.5);
        assert_eq!(load_pct(90_000, Some(60_000), 0, 0, &p), 0.95); // late: never "done" before it answers
        assert_eq!(load_pct(1, None, p.vram_b[0] / 2, 0, &p), 0.5);
        assert_eq!(load_pct(1, None, 0, (p.vram_b[0] + p.ram_b) / 4, &p), 0.25); // still reading the file
    }

    #[test]
    fn machines_hybrid_or_ram_alerts_only_for_a_model_that_fits_the_empty_gpus() {
        // ~82 GB: larger than any GPUs here
        let flash = Layout { expert_b: vec![GB * 3 / 2; 48], expert_layers: 48, ..dense(48, 0.2, 0) };
        let models = [("4B", dense(36, 0.1, 0)), ("27B", dense(64, 0.27, 0)), ("flash", flash)];
        let fits = |r: Vec<u64>| -> Vec<&str> {
            models.iter().filter(|(_, l)| fits_gpus(l, 4096, &r)).map(|(k, _)| *k).collect()
        };
        // the model fits the machine's empty GPUs whole (else hybrid/RAM is normal)
        assert_eq!(fits(room(&[22, 22])), ["4B", "27B"]);
        assert_eq!(fits(room(&[6])), ["4B"]);
        assert!(fits(room(&[])).is_empty());
        // modeAlert (lib/events) is not a runner rule: not ported here
    }

    #[test]
    fn full_b_is_weights_cache_head_and_one_cards_buffers() {
        let l = dense(2, 1.0, 10);
        assert_eq!(full_b(&l, 100), 2 * GB + 2 * 1000 + GB + GPU_HEAD_B);
    }
}

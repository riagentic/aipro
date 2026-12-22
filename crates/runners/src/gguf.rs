//! A GGUF file's header: its metadata and every tensor with its exact size —
//! what the llama planner (`llama_plan`) places layer by layer. Bytes in,
//! facts out. Only the header is read; a big vocabulary makes it a few MB,
//! so a short read is [`GgufError::Short`] and the caller reads more.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::LazyLock;

use regex::Regex;

/// A metadata value. Numbers of every width are `f64` (as in JS); arrays
/// keep numbers (bools as 1/0) — string arrays (the vocabulary) are walked past.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Num(f64),
    Str(String),
    Bool(bool),
    Arr(Vec<f64>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub size_b: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GgufHead {
    pub kv: BTreeMap<String, Value>,
    pub tensors: Vec<Tensor>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum GgufError {
    /// The header runs past the bytes given: read more.
    Short,
    /// Not a (supported) GGUF file.
    Bad(String),
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Short => f.write_str("gguf: header past the read"),
            Self::Bad(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for GgufError {}

/// "GGUF", little-endian.
const MAGIC: u32 = 0x4655_4747;

struct Reader<'a> {
    buf: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: u64) -> Result<&'a [u8], GgufError> {
        let n = usize::try_from(n).map_err(|_| GgufError::Short)?;
        let end = self.at.checked_add(n).filter(|&e| e <= self.buf.len()).ok_or(GgufError::Short)?;
        let s = &self.buf[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        Ok(self.take(N as u64)?.try_into().unwrap())
    }
    fn u32(&mut self) -> Result<u32, GgufError> {
        self.arr().map(u32::from_le_bytes)
    }
    fn u64(&mut self) -> Result<u64, GgufError> {
        self.arr().map(u64::from_le_bytes)
    }
    fn str(&mut self) -> Result<String, GgufError> {
        let n = self.u64()?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn scalar(&mut self, t: u32) -> Result<Value, GgufError> {
        let num = |x: f64| Ok(Value::Num(x));
        match t {
            0 => num(self.arr().map(u8::from_le_bytes)?.into()),
            1 => num(self.arr().map(i8::from_le_bytes)?.into()),
            2 => num(self.arr().map(u16::from_le_bytes)?.into()),
            3 => num(self.arr().map(i16::from_le_bytes)?.into()),
            4 => num(self.u32()?.into()),
            5 => num(self.arr().map(i32::from_le_bytes)?.into()),
            6 => num(self.arr().map(f32::from_le_bytes)?.into()),
            7 => Ok(Value::Bool(self.arr::<1>()?[0] != 0)),
            8 => self.str().map(Value::Str),
            10 => num(self.u64()? as f64),
            11 => num(self.arr().map(i64::from_le_bytes)? as f64),
            12 => num(self.arr().map(f64::from_le_bytes)?),
            _ => Err(GgufError::Bad(format!("gguf: unknown value type {t}"))),
        }
    }
}

/// Parse a header from the file's first bytes; `file_b` sizes the last tensor.
pub fn parse_gguf(buf: &[u8], file_b: u64) -> Result<GgufHead, GgufError> {
    let mut r = Reader { buf, at: 0 };
    if r.u32()? != MAGIC {
        return Err(GgufError::Bad("not a GGUF file".into()));
    }
    let version = r.u32()?;
    if version < 2 {
        return Err(GgufError::Bad(format!("gguf: version {version} is too old")));
    }
    let n_tensors = r.u64()?;
    let n_kv = r.u64()?;
    let mut kv = BTreeMap::new();
    for _ in 0..n_kv {
        let key = r.str()?;
        let t = r.u32()?;
        if t != 9 {
            kv.insert(key, r.scalar(t)?);
            continue;
        }
        let et = r.u32()?;
        let n = r.u64()?;
        let mut items = Vec::new();
        for _ in 0..n {
            items.push(match r.scalar(et)? {
                Value::Num(x) => x,
                Value::Bool(b) => f64::from(u8::from(b)),
                _ => 0.0,
            });
        }
        // Numbers per layer are kept; the vocabulary (strings) is walked past.
        if et != 8 {
            kv.insert(key, Value::Arr(items));
        }
    }
    let mut infos = Vec::new();
    for _ in 0..n_tensors {
        let name = r.str()?;
        let dims = r.u32()?;
        r.take(8 * u64::from(dims) + 4)?; // shape and type: the size comes from the offsets
        infos.push((name, r.u64()?));
    }
    let align = match kv.get("general.alignment") {
        Some(Value::Num(a)) => (*a as u64).max(1),
        _ => 32,
    };
    let data = (r.at as u64).div_ceil(align) * align;
    infos.sort_by_key(|x| x.1);
    let ends: Vec<u64> = infos.iter().skip(1).map(|x| x.1).chain([file_b.saturating_sub(data)]).collect();
    let tensors = infos
        .into_iter()
        .zip(ends)
        .map(|((name, offset), end)| Tensor { name, size_b: end.saturating_sub(offset) })
        .collect();
    Ok(GgufHead { kv, tensors })
}

/// What the planner needs, per repeating layer.
#[derive(Debug, Clone, PartialEq)]
pub struct Layout {
    pub n_layer: usize,
    pub ctx_train: u64,
    /// Weights llama.cpp offloads with the layer (attention, norms, shared experts).
    pub layer_b: Vec<u64>,
    /// Routed experts — what `--n-cpu-moe` keeps in RAM.
    pub expert_b: Vec<u64>,
    /// The output head: on the last GPU when every layer is offloaded.
    pub out_b: u64,
    /// The token embeddings (also per-layer ones): always in RAM.
    pub host_b: u64,
    /// KV cache per token, per layer (f16).
    pub kv_tok_b: Vec<u64>,
    /// Per layer: sliding-window size in tokens, 0 = full attention.
    pub window: Vec<u64>,
    /// Layers that have routed experts.
    pub expert_layers: usize,
}

static LAYER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^blk\.([0-9]+)\.").unwrap());
/// `ffn_{up,down,gate,gate_up}_exps` — routed only, not `_shexp`.
static EXPERTS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"_exps(?-u:\b)").unwrap());

/// Far past any model: a broken file's count would ask for more memory than there is.
const MAX_LAYERS: usize = 10_000;

/// One model's layout from its header(s) — every shard of a split model.
pub fn layout_of(heads: &[GgufHead]) -> Layout {
    let kv: BTreeMap<&str, &Value> = heads.iter().flat_map(|h| &h.kv).map(|(k, v)| (k.as_str(), v)).collect();
    let arch = match kv.get("general.architecture") {
        Some(Value::Str(s)) => s.clone(),
        Some(Value::Num(x)) => x.to_string(),
        Some(Value::Bool(b)) => b.to_string(),
        Some(Value::Arr(a)) => a.iter().map(f64::to_string).collect::<Vec<_>>().join(","),
        None => String::new(),
    };
    let get = |k: &str| kv.get(format!("{arch}.{k}").as_str()).copied();
    let n = |k: &str, d: f64| match get(k) {
        Some(Value::Num(x)) => *x,
        _ => d,
    };
    let per_layer = |k: &str, i: usize, d: f64| match get(k) {
        Some(Value::Arr(a)) => a.get(i).copied().unwrap_or(d),
        Some(Value::Num(x)) => *x,
        _ => d,
    };
    let n_layer = (n("block_count", 0.0) as usize).min(MAX_LAYERS);
    let mut layer_b = vec![0; n_layer];
    let mut expert_b = vec![0; n_layer];
    let mut out_b = 0;
    let mut host_b = 0;
    let tensors = || heads.iter().flat_map(|h| &h.tensors);
    for t in tensors() {
        if let Some(l) = LAYER.captures(&t.name) {
            let i = l[1].parse().unwrap_or(usize::MAX);
            // Layers past block_count (a draft head, MTP) load with the model.
            if i >= n_layer {
                out_b += t.size_b;
            } else if EXPERTS.is_match(&t.name) {
                expert_b[i] += t.size_b;
            } else {
                layer_b[i] += t.size_b;
            }
        } else if t.name.contains("token_embd") {
            host_b += t.size_b;
        } else {
            out_b += t.size_b;
        }
    }
    // A tied head (no output.weight) is the token table, copied to the GPU.
    if !tensors().any(|t| t.name == "output.weight") {
        out_b += tensors().find(|t| t.name == "token_embd.weight").map_or(0, |t| t.size_b);
    }
    let embd = n("embedding_length", 0.0);
    let heads0 = n("attention.head_count", 1.0);
    let k_len = n("attention.key_length", embd / heads0);
    let v_len = n("attention.value_length", embd / heads0);
    let mla = n("attention.kv_lora_rank", 0.0);
    let rope = n("rope.dimension_count", 0.0);
    let every = n("full_attention_interval", 0.0); // Qwen3-Next: the rest are recurrent
    // Sliding-window layers (Gemma): a per-layer flag array, or a period with
    // every p-th layer full. Absent: every layer counted full (over, never under).
    let win = n("attention.sliding_window", 0.0);
    let pattern = get("attention.sliding_window_pattern");
    let windowed = |i: usize| {
        win > 0.0
            && match pattern {
                Some(Value::Arr(a)) => a.get(i).is_some_and(|&x| x != 0.0 && !x.is_nan()),
                Some(Value::Num(p)) => *p > 0.0 && (i + 1) as f64 % p != 0.0,
                _ => false,
            }
    };
    let window: Vec<u64> = (0..n_layer).map(|i| if windowed(i) { win as u64 } else { 0 }).collect();
    let kv_tok_b = (0..n_layer)
        .map(|i| {
            if every > 0.0 && (i + 1) as f64 % every != 0.0 {
                return 0;
            }
            if mla > 0.0 {
                return ((mla + rope) * 2.0) as u64; // latent cache, shared by the heads
            }
            let swa = window[i] > 0;
            let k = if swa { n("attention.key_length_swa", k_len) } else { k_len };
            let v = if swa { n("attention.value_length_swa", v_len) } else { v_len };
            (per_layer("attention.head_count_kv", i, heads0) * (k + v) * 2.0) as u64
        })
        .collect();
    Layout {
        n_layer,
        ctx_train: n("context_length", 0.0) as u64,
        expert_layers: expert_b.iter().filter(|&&b| b > 0).count(),
        layer_b,
        expert_b,
        out_b,
        host_b,
        kv_tok_b,
        window,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) enum V {
        N(u32),
        A(Vec<u32>),
    }

    /// A GGUF header: metadata (u32 numbers, u32 arrays) and tensors at
    /// offsets (name, size in bytes). Returns the bytes and the file size.
    pub(crate) fn gguf(kv: &[(&str, V)], tensors: &[(&str, u64)]) -> (Vec<u8>, u64) {
        let mut out = Vec::new();
        let u32_ = |o: &mut Vec<u8>, n: u32| o.extend(n.to_le_bytes());
        let u64_ = |o: &mut Vec<u8>, n: u64| o.extend(n.to_le_bytes());
        let str_ = |o: &mut Vec<u8>, s: &str| {
            u64_(o, s.len() as u64);
            o.extend(s.as_bytes());
        };
        u32_(&mut out, 0x4655_4747);
        u32_(&mut out, 3);
        u64_(&mut out, tensors.len() as u64);
        u64_(&mut out, kv.len() as u64);
        for (k, v) in kv {
            str_(&mut out, k);
            match v {
                V::A(a) => {
                    u32_(&mut out, 9);
                    u32_(&mut out, 4);
                    u64_(&mut out, a.len() as u64);
                    a.iter().for_each(|&x| u32_(&mut out, x));
                }
                V::N(x) => {
                    u32_(&mut out, 4);
                    u32_(&mut out, *x);
                }
            }
        }
        let mut off = 0;
        for (name, size) in tensors {
            str_(&mut out, name);
            u32_(&mut out, 1);
            u64_(&mut out, *size);
            u32_(&mut out, 0);
            u64_(&mut out, off);
            off += size;
        }
        let data = (out.len() as u64).div_ceil(32) * 32;
        (out, data + off)
    }

    // llama-plan.test.ts
    #[test]
    fn tensors_sized_by_offsets_experts_head_and_token_table_apart() {
        let (buf, file_b) = gguf(
            &[("general.architecture", V::N(0)), ("block_count", V::N(2))],
            &[
                ("token_embd.weight", 100),
                ("blk.0.attn_q.weight", 10),
                ("blk.0.ffn_up_exps.weight", 40),
                ("blk.1.attn_q.weight", 10),
                ("blk.1.ffn_up_shexp.weight", 5),
                ("output.weight", 30),
            ],
        );
        let h = parse_gguf(&buf, file_b).unwrap();
        assert_eq!(h.tensors.iter().map(|t| t.size_b).collect::<Vec<_>>(), [100, 10, 40, 10, 5, 30]);
        assert_eq!(parse_gguf(&buf[..40], file_b), Err(GgufError::Short)); // read more
    }

    #[test]
    fn not_gguf_and_old_versions_are_bad() {
        let (mut buf, file_b) = gguf(&[], &[]);
        buf[4] = 1;
        assert_eq!(parse_gguf(&buf, file_b), Err(GgufError::Bad("gguf: version 1 is too old".into())));
        buf[0] = 0;
        assert_eq!(parse_gguf(&buf, file_b), Err(GgufError::Bad("not a GGUF file".into())));
    }

    // llama-plan.test.ts
    #[test]
    fn layout_sliding_window_latent_attention_tied_head() {
        let head = |more: Vec<(&str, V)>, extra: &[(&str, u64)]| {
            let mut kv = vec![
                ("x.block_count", V::N(2)),
                ("x.embedding_length", V::N(64)),
                ("x.attention.head_count", V::N(4)),
                ("x.attention.head_count_kv", V::N(2)),
            ];
            kv.extend(more);
            let mut ts = vec![
                ("token_embd.weight", 64),
                ("blk.0.attn_k.weight", 8),
                ("blk.1.attn_k.weight", 8),
                ("blk.1.ffn_down_exps.weight", 16),
            ];
            ts.extend_from_slice(extra);
            let (buf, file_b) = gguf(&kv, &ts);
            let mut h = parse_gguf(&buf, file_b).unwrap();
            h.kv.insert("general.architecture".into(), Value::Str("x".into()));
            layout_of(&[h])
        };
        let l = head(vec![], &[("output.weight", 32)]);
        assert_eq!((l.layer_b, l.expert_b, l.out_b, l.host_b, l.expert_layers), (vec![8, 8], vec![0, 16], 32, 64, 1));
        assert_eq!(l.kv_tok_b, [2 * 32 * 2, 2 * 32 * 2]); // kv heads × (k + v) × f16
        assert_eq!(head(vec![], &[]).out_b, 64); // tied: the token table again, on the GPU
        let swa = head(
            vec![("x.attention.sliding_window", V::N(128)), ("x.attention.sliding_window_pattern", V::A(vec![1, 0]))],
            &[],
        );
        assert_eq!(swa.window, [128, 0]);
        let mla = head(vec![("x.attention.kv_lora_rank", V::N(32)), ("x.rope.dimension_count", V::N(8))], &[]);
        assert_eq!(mla.kv_tok_b, [80, 80]);
    }

    #[test]
    fn layout_period_window_and_recurrent_layers() {
        let kv = |more: Vec<(&str, V)>| {
            let mut kv = vec![
                ("general.architecture", V::N(0)),
                ("0.block_count", V::N(4)),
                ("0.attention.head_count_kv", V::N(1)),
                ("0.attention.key_length", V::N(4)),
                ("0.attention.value_length", V::N(4)),
            ];
            kv.extend(more);
            let (buf, file_b) = gguf(&kv, &[]);
            layout_of(&[parse_gguf(&buf, file_b).unwrap()])
        };
        // every 2nd layer full: the others windowed
        let p = kv(vec![("0.attention.sliding_window", V::N(64)), ("0.attention.sliding_window_pattern", V::N(2))]);
        assert_eq!(p.window, [64, 0, 64, 0]);
        // Qwen3-Next: only every 4th layer has a KV cache
        assert_eq!(kv(vec![("0.full_attention_interval", V::N(4))]).kv_tok_b, [0, 0, 0, 16]);
    }

    /// A broken file's layer count is not an allocation of that size (it would end aipro).
    #[test]
    fn a_broken_layer_count_is_bounded() {
        let kv = [("block_count", V::N(u32::MAX))];
        let (buf, size) = gguf(&kv, &[]);
        let mut head = parse_gguf(&buf, size).unwrap();
        head.kv = BTreeMap::from([(".block_count".into(), Value::Num(1e15))]);
        assert_eq!(layout_of(&[head]).n_layer, MAX_LAYERS);
    }
}

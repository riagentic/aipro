//! Need → model: the provider's one decision. Pure; tested without a GPU.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use aipro_contract::{Cap, DeclineKind, Declined, Need, Quality, Served, Task, TaskId, Why, declined};
use regex::Regex;

use crate::defaults::{fallback, recommended, tiered};
use crate::models::{Model, speaks, vram_need};
use crate::taskdef::{def_of, serves, task_id, task_str};

/// JS `Number.MAX_SAFE_INTEGER`: "no limit" for a byte count.
pub const UNLIMITED: u64 = 9_007_199_254_740_991;

#[derive(Clone, Debug, PartialEq)]
pub struct Ctx<'a> {
    pub models: &'a [Model],
    pub vram_total_b: u64,
    pub vram_free_b: u64,
    pub ram_free_b: u64,
    /// Model id → live requests.
    pub busy: BTreeMap<String, usize>,
    /// Task → model id.
    pub preferred: BTreeMap<TaskId, String>,
    pub max_parallel: usize,
}

impl Ctx<'_> {
    /// What one model may use: usable GPU memory + free RAM.
    pub fn fit_b(&self) -> u64 {
        self.vram_total_b.saturating_add(self.ram_free_b)
    }
    /// Busy ignored and memory free: what a request gets once it has room — a default is a default
    /// even while it works.
    pub fn calm(&self) -> Self {
        Ctx { busy: BTreeMap::new(), vram_free_b: UNLIMITED, ..self.clone() }
    }
}

/// The model chosen for a need.
#[derive(Clone, Debug, PartialEq)]
pub struct Picked<'a> {
    pub model: &'a Model,
    pub task: Task,
    pub why: Why,
    pub note: String,
}

pub type Pick<'a> = Result<Picked<'a>, Declined>;

/// An unknown size (an adopted runtime that does not say) sorts last.
fn size(m: &Model) -> u64 {
    if m.size_b == 0 { UNLIMITED } else { m.size_b }
}
fn downloads(m: &Model) -> bool {
    m.download_b.is_some_and(|b| b > 0)
}

/// Candidates for a task, the ONE we'd use first on top: pinned → loaded → on disk → smallest (a
/// download is the last resort). A by-name model is never one unless the user pinned it or the task
/// is its own (lip-sync). Sharing a loaded model beats loading a better one (spec goal 3).
pub fn rank<'a>(task: Task, ctx: &Ctx<'a>, paid: bool) -> Vec<&'a Model> {
    let pref = ctx.preferred.get(&task_id(task));
    let own = def_of(task).by_name;
    let is_pref = |m: &Model| pref.is_some_and(|p| *p == m.id);
    let score = |m: &Model| {
        if is_pref(m) {
            0
        } else if m.loaded {
            1
        } else if downloads(m) {
            3
        } else {
            2
        }
    };
    let mut out: Vec<&Model> = ctx
        .models
        .iter()
        .filter(|m| serves(m, task) && m.ready && (paid || !m.paid) && (m.by_name != Some(true) || own || is_pref(m)))
        .collect();
    out.sort_by_key(|m| (score(m), size(m)));
    out
}

/// Size in billions of parameters, from "11.9B" / "qwen3:1.7b" / "Qwen3.8-27B".
pub fn billions(s: &str) -> f64 {
    static RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"([0-9]+(?:\.[0-9]+)?)\s*([bBtTmM])").expect("a valid pattern"));
    // JS's `(?![a-zA-Z])` after the unit: the first match not followed by a letter.
    let mut at = 0;
    while let Some(c) = RE.captures_at(s, at) {
        let whole = c.get(0).expect("match");
        if !s[whole.end()..].starts_with(|ch: char| ch.is_ascii_alphabetic()) {
            let n: f64 = c[1].parse().unwrap_or(0.0);
            return match c[2].to_ascii_lowercase().as_str() {
                "t" => n * 1000.0,
                "m" => n / 1000.0,
                _ => n,
            };
        }
        at = whole.start() + s[whole.start()..].chars().next().map_or(1, char::len_utf8);
    }
    0.0
}

static XL: LazyLock<Regex> = LazyLock::new(|| Regex::new("(?i)xl").expect("a valid pattern"));
static LARGE_END: LazyLock<Regex> = LazyLock::new(|| Regex::new("(?i)large(-v[0-9])?$").expect("a valid pattern"));
static LARGE_V23: LazyLock<Regex> = LazyLock::new(|| Regex::new("(?i)large-v[23]").expect("a valid pattern"));
static TURBO_MEDIUM: LazyLock<Regex> = LazyLock::new(|| Regex::new("(?i)turbo|medium").expect("a valid pattern"));
static VOICE_BEST: LazyLock<Regex> = LazyLock::new(|| Regex::new("(?i)xtts|chatterbox|f5").expect("a valid pattern"));
static KOKORO: LazyLock<Regex> = LazyLock::new(|| Regex::new("(?i)kokoro").expect("a valid pattern"));

/// JS `/large(-v\d)?$|large-v[23](?!-turbo)/i`: the full whisper models.
fn whisper_large(name: &str) -> bool {
    LARGE_END.is_match(name)
        || LARGE_V23
            .find_iter(name)
            .any(|m| !name[m.end()..].get(..6).is_some_and(|s| s.eq_ignore_ascii_case("-turbo")))
}

/// The best quality a model reaches for a task. Paid services: best.
pub fn tier_of(m: &Model, t: Task) -> Quality {
    if m.paid {
        return Quality::Best;
    }
    if let Some(q) = m.tier {
        return q;
    }
    // A model the profiles name is that quality for this task, whatever its size says (Hy-MT2 is
    // "low" for coding; Flash-Next is "best"), and so is its stand-in.
    let id = task_id(t);
    let named = |tid: &str| tid == m.id || fallback(tid) == Some(m.id.as_str());
    if let Some(&q) = [Quality::Best, Quality::Normal, Quality::Low].iter().find(|&&q| tiered(id, q).is_some_and(named))
    {
        return q;
    }
    match def_of(t).cap {
        Cap::Music => return if XL.is_match(&m.name) { Quality::Best } else { Quality::Normal },
        Cap::Transcribe => {
            return if whisper_large(&m.name) {
                Quality::Best
            } else if TURBO_MEDIUM.is_match(&m.name) {
                Quality::Normal
            } else {
                Quality::Low
            };
        }
        Cap::Speech => {
            return if VOICE_BEST.is_match(&m.name) {
                Quality::Best
            } else if KOKORO.is_match(&m.name) {
                Quality::Normal
            } else {
                Quality::Low
            };
        }
        _ => {}
    }
    let b = Some(billions(&m.params)).filter(|&b| b != 0.0).unwrap_or_else(|| billions(&m.name));
    if b == 0.0 {
        Quality::Normal
    } else if b < 4.0 {
        Quality::Low
    } else if b < 14.0 {
        Quality::Normal
    } else {
        Quality::Best
    }
}

/// The best quality this machine reaches for a task (None: none).
pub fn max_tier(cands: &[&Model], task: Task) -> Option<Quality> {
    cands.iter().map(|m| tier_of(m, task)).fold(None, |a, t| if a.is_none_or(|a| t > a) { Some(t) } else { a })
}

/// `q` is a minimum: the first ranked model (pinned → loaded → smallest) that reaches it; else the
/// best this machine has.
pub fn by_quality<'a>(
    cands: &[&'a Model],
    q: Quality,
    fit_b: u64,
    task: Task,
    pref: Option<&str>,
) -> Option<&'a Model> {
    let fit: Vec<&Model> = cands.iter().copied().filter(|m| m.paid || vram_need(m) <= fit_b as f64).collect();
    let tier = |m: &Model| tier_of(m, task);
    let ok: Vec<&Model> = fit.iter().copied().filter(|m| tier(m) >= q).collect();
    // The first in rank order that is good enough — and among the equally available (loaded / on disk
    // / to download), the closest to what was asked: "low" is the light one, not merely the first.
    // Pinned stays first.
    let at = |m: &Model| {
        if m.loaded {
            0
        } else if downloads(m) {
            2
        } else {
            1
        }
    };
    if let Some(&first) = ok.first() {
        if pref == Some(first.id.as_str()) {
            return Some(first);
        }
        return ok.into_iter().filter(|m| at(m) == at(first)).reduce(|a, m| if tier(m) < tier(a) { m } else { a });
    }
    // Else the highest tier here, in rank order (never a download over a file).
    fit.into_iter().reduce(|a, m| if tier(m) > tier(a) { m } else { a })
}

fn find<'a>(ctx: &Ctx<'a>, id: &str) -> Option<&'a Model> {
    ctx.models.iter().find(|m| m.id == id || m.name == id)
}

/// Why a named model can't serve this need right now, or None if it can.
fn unusable(m: Option<&Model>, need: &Need, fit_b: u64) -> Option<String> {
    let Some(m) = m else {
        return Some(format!("unknown model \"{}\"", need.model.as_deref().unwrap_or("")));
    };
    let lang = need.lang.as_deref();
    if !m.ready {
        Some(format!("{}: {}", m.id, m.not_ready.as_deref().unwrap_or("its engine is not running")))
    } else if m.paid && need.paid != Some(true) {
        Some(format!("{} is a paid service — ask with paid: true", m.id))
    } else if let Some(t) = need.task.filter(|&t| !serves(m, t)) {
        Some(format!("{} cannot do \"{}\"", m.id, task_str(t)))
    } else if !speaks(m, lang) {
        Some(format!("{} does not speak \"{}\"", m.id, lang.unwrap_or("")))
    } else if need.edit == Some(true) && m.edits != Some(true) {
        Some(format!("{} cannot change a given image", m.id))
    } else if !m.paid && vram_need(m) > fit_b as f64 {
        Some(format!("{} needs more memory than this machine has", m.id))
    } else if need.task.is_none() && m.tasks.is_empty() {
        // TS answered "ok" with no task here, and failed later on it.
        Some(format!("{} serves no task", m.id))
    } else {
        None
    }
}

fn unsupported(reason: String) -> Declined {
    declined(DeclineKind::Unsupported, reason)
}

fn choose<'a>(need: &Need, ctx: &Ctx<'a>, fit_b: u64) -> Pick<'a> {
    if let Some(name) = need.model.as_deref().filter(|s| !s.is_empty()) {
        let m = find(ctx, name);
        let Some(no) = unusable(m, need, fit_b) else {
            let m = m.expect("usable");
            let task = need.task.unwrap_or_else(|| Task::Cap(m.tasks[0]));
            return Ok(Picked { model: m, task, why: Why::Asked, note: String::new() });
        };
        if need.strict == Some(true) || need.task.is_none() {
            return Err(unsupported(no));
        }
        let alt = choose(&Need { model: None, ..need.clone() }, ctx, fit_b)?;
        return Ok(Picked { why: Why::Fallback, note: no, ..alt });
    }
    let Some(task) = need.task else {
        return Err(unsupported("need: give a task, a model, or both".into()));
    };
    let t = task_str(task);
    let all = rank(task, ctx, need.paid == Some(true));
    if all.is_empty() {
        let why = ctx
            .models
            .iter()
            .find(|m| serves(m, task) && m.not_ready.as_deref().is_some_and(|s| !s.is_empty()))
            .and_then(|m| m.not_ready.as_deref());
        let why = why.map_or(String::new(), |w| format!(" — {w}"));
        return Err(unsupported(format!("no model on this machine can do \"{t}\"{why}")));
    }
    let lang = need.lang.as_deref();
    let voiced: Vec<&Model> = all.iter().copied().filter(|m| speaks(m, lang)).collect();
    let cands: Vec<&Model> =
        voiced.iter().copied().filter(|m| need.edit != Some(true) || m.edits == Some(true)).collect();
    if !voiced.is_empty() && cands.is_empty() {
        return Err(unsupported(format!(
            "no \"{t}\" model here changes a given image — install one that edits (e.g. media/qwen-image-21)"
        )));
    }
    if cands.is_empty() {
        let mut have: Vec<&str> = vec![];
        for l in all.iter().flat_map(|m| m.langs.iter().flatten()) {
            if !have.contains(&l.as_str()) {
                have.push(l);
            }
        }
        // One that does, but is never picked by itself (XTTS): the caller may name it.
        let named =
            ctx.models.iter().find(|m| m.by_name == Some(true) && serves(m, task) && m.ready && speaks(m, lang));
        return Err(unsupported(format!(
            "no \"{t}\" model here speaks \"{}\" (have: {}){}",
            lang.unwrap_or(""),
            have.join(", "),
            named.map_or(String::new(), |m| format!(" — {} does, by name only", m.id))
        )));
    }
    let want = need.quality.unwrap_or(Quality::Normal);
    let id = task_id(task);
    let pref = ctx.preferred.get(&id).map(String::as_str).filter(|p| !p.is_empty());
    // `preferred` also carries RECOMMENDED (ctx merges them); a value equal to it is aipro's own
    // default, not the user's choice — the profile for the asked quality is the more specific default
    // then (the pool drops a choice equal to RECOMMENDED, so a user's value is never that one).
    let own = pref.is_some_and(|p| Some(p) != recommended(id));
    // a default not here gives way to its stand-in (Basalt's pack → the GGUF on llama.cpp)
    let here = |tid: &str| cands.iter().copied().find(|m| m.id == tid && vram_need(m) <= fit_b as f64);
    let or_stand_in = |tid: &'static str| here(tid).or_else(|| fallback(tid).and_then(here));
    let pref = pref.map(|p| match fallback(p) {
        Some(f) if !own && !cands.iter().any(|m| m.id == p) => f,
        _ => p,
    });
    let top = if own { None } else { tiered(id, want) }.and_then(or_stand_in);
    let Some(model) = top.or_else(|| by_quality(&cands, want, fit_b, task, pref)) else {
        return Err(unsupported(format!("every \"{t}\" model is too big for this machine")));
    };
    let why = if pref == Some(model.id.as_str()) {
        Why::Pinned
    } else if model.loaded {
        Why::Shared
    } else {
        Why::Quality
    };
    let got = tier_of(model, task);
    // A profile's model is the answer to the ask even when its size would rate it lower (Hy-MT2
    // pinned "low" by the table, say).
    let note = if top.is_some() || got >= want {
        String::new()
    } else {
        format!("asked {}; the best here is {}", want.as_str(), got.as_str())
    };
    Ok(Picked { model, task, why, note })
}

/// The model for `need` now, or why not: unsupported here, or busy (slots, free memory) for a while.
pub fn pick<'a>(need: &Need, ctx: &Ctx<'a>) -> Pick<'a> {
    let p = choose(need, ctx, ctx.fit_b())?;
    let m = p.model;
    if ctx.busy.get(&m.id).copied().unwrap_or(0) >= ctx.max_parallel {
        return Err(Declined {
            retry_after_ms: Some(2_000),
            can_queue: Some(true),
            ..declined(DeclineKind::Busy, format!("{} is serving {} requests", m.id, ctx.max_parallel))
        });
    }
    if !m.loaded && !m.paid && vram_need(m) > ctx.vram_free_b.saturating_add(ctx.ram_free_b) as f64 {
        return Err(Declined {
            retry_after_ms: Some(10_000),
            can_queue: Some(true),
            ..declined(DeclineKind::Busy, format!("not enough free memory to load {} now", m.id))
        });
    }
    Ok(p)
}

/// What serves a lease / served a result, as an app reads it.
pub fn served(m: &Model, task: Task, why: Why, note: &str) -> Served {
    Served {
        model: m.id.clone(),
        name: m.name.clone(),
        engine: m.runtime.as_str().into(),
        task,
        why,
        note: note.into(),
        tier: tier_of(m, task),
        paid: m.paid,
        loaded: m.loaded,
        size_b: m.size_b,
        params: m.params.clone(),
        quant: m.quant.clone(),
    }
}

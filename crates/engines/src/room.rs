//! GPU referee: before any cold load, make sure one GPU has the room (or, for a model that may
//! spread, a few together) — after each one's reserve for the OS and monitors. Frees idle models
//! (biggest first) when that can make room, re-measures; else a model with a planner goes hybrid —
//! the GPUs' free room and RAM the rest — one such model at a time; an engine that spills by itself
//! ([`ensure_room_spill`]) loads on one GPU's free room, the rest in RAM. Anything else is refused
//! with "busy:" rather than ever overcommitting.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use aipro_io::probe;
use aipro_io::proc::{POLICY, Proc};
use aipro_pick::models::{RuntimeId, parse_ollama};
use aipro_runners::hw::{GB, Gpu, Hw, RAM_HEAD_B, Reserves, free_of, place_on, roomiest, usable_of};
use aipro_runners::llama_plan::Plan;
use tokio::sync::{Semaphore, oneshot};

use crate::engines::{self, Engine};
use crate::events::unload_why;
use crate::{lock, pool};

/// Where a load goes: CUDA indexes, the room each one has, and — for a planned model — its plan
/// over those GPUs, in the same order.
#[derive(Debug, Clone, PartialEq)]
pub struct Room {
    pub cuda: Vec<String>,
    pub free_b: Vec<u64>,
    pub plan: Option<Plan>,
    /// Host RAM free after the RAM margin, as the planner saw it.
    pub ram_b: u64,
}

/// A model that plans its own layers (`aipro_runners::llama_plan`): it may go hybrid — GPUs and
/// RAM — one such model at a time.
pub struct Planner<'a> {
    pub id: &'a str,
    /// `room`: free GPU memory after reserves, a GPU without a monitor first and the roomiest
    /// first within each kind; then free RAM.
    pub plan: &'a (dyn Fn(&[u64], u64) -> Option<Plan> + Sync),
}

/// A placement's turn: held until its memory shows on the GPUs, `LOAD_MS` pass, or this is
/// dropped — the load is done, failed or cancelled. Keep it for the load; given the load's
/// process ([`Turn::holds`]), a dropped turn outlasts it.
pub struct Turn {
    ended: Option<oneshot::Sender<()>>,
    proc: Option<Proc>,
}

impl Turn {
    /// The load's process: a turn dropped before the load ends (a cancel, a failure) stays held
    /// until that process is gone, its GPU memory really free — the next placement measures it
    /// right instead of finding the room a dying load still holds. `done` when the load ends.
    pub fn holds(mut self, p: Proc) -> Self {
        self.proc = Some(p);
        self
    }

    /// The load ended: the turn ends with it.
    pub fn done(mut self) {
        self.proc = None;
        self.ended = None;
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        let (Some(ended), Some(p)) = (self.ended.take(), self.proc.take()) else { return };
        // A cancelled or failed load: its half-up server goes (no graceful stop: nothing to
        // flush), and the turn ends only once it is gone.
        drop(tokio::spawn(async move {
            p.stop(Duration::ZERO).await;
            _ = p.wait().await;
            drop(ended);
        }));
    }
}

// The model loaded hybrid, if any: a second one would fight it for RAM and the GPUs' last room,
// so it is refused instead.
static HYBRID: Mutex<Option<String>> = Mutex::new(None);

/// The hybrid model is gone (unloaded, exited, or its load failed).
pub fn hybrid_ended(id: &str) {
    let mut h = lock(&HYBRID);
    if h.as_deref() == Some(id) {
        *h = None;
    }
}

// One load at a time: two loads measured at once would both count the same free memory, and one
// runs out (measured: Hy-MT2 failed beside a parallel load). A placement holds the turn until its
// memory shows on the GPUs — or its `Turn` is dropped, or LOAD_MS.
const LOAD_MS: Duration = Duration::from_secs(180);
static TURN: Semaphore = Semaphore::const_new(1);

/// NVIDIA GPUs with `need_b` free after reserves: one, or — `spread` — the fewest that hold it
/// together; with a `planner`, the GPUs its plan uses. `in_use`: model ids this request may not
/// take (running ones, and those within their grace) — never freed. `cards`: only these GPU ids
/// (a runner built for some cards only). `log`: the engine's log, told what the referee does.
pub async fn ensure_room_on(
    need_b: u64,
    in_use: &[String],
    log: Option<&Proc>,
    spread: bool,
    planner: Option<&Planner<'_>>,
    cards: Option<&[String]>,
) -> Result<(Room, Turn), String> {
    turn_on(Ask { need_b, spread, planner, cards, floor_b: None }, in_use, log).await
}

/// What a load asks of the referee.
#[derive(Clone, Copy)]
struct Ask<'a, 'p> {
    need_b: u64,
    spread: bool,
    planner: Option<&'a Planner<'p>>,
    cards: Option<&'a [String]>,
    /// The engine keeps what does not fit in RAM, given this much GPU memory.
    floor_b: Option<u64>,
}

async fn turn_on(ask: Ask<'_, '_>, in_use: &[String], log: Option<&Proc>) -> Result<(Room, Turn), String> {
    let permit = TURN.acquire().await.map_err(|e| e.to_string())?;
    let (room, on, need) = place(ask, in_use, log).await?;
    let (tx, mut ended) = oneshot::channel();
    let used_at: u64 = on.iter().map(|g| g.used_b).sum();
    let ids: Vec<String> = on.into_iter().map(|g| g.id).collect();
    tokio::spawn(async move {
        let _turn = permit;
        let t0 = Instant::now();
        let shows = async || {
            let Ok(p) = pool() else { return false };
            let now: u64 = p.probe().await.hw.gpus.iter().filter(|g| ids.contains(&g.id)).map(|g| g.used_b).sum();
            now.saturating_sub(used_at) as f64 >= need as f64 * 0.8
        };
        loop {
            let tick = async {
                tokio::time::sleep(Duration::from_secs(1)).await;
                t0.elapsed() > LOAD_MS || shows().await
            };
            tokio::select! {
                _ = &mut ended => break,
                done = tick => if done { break },
            }
        }
    });
    Ok((room, Turn { ended: Some(tx), proc: None }))
}

/// CUDA index of one NVIDIA GPU with `need_b` free after reserves.
pub async fn ensure_room(need_b: u64, in_use: &[String], log: Option<&Proc>) -> Result<(String, Turn), String> {
    let (room, turn) = ensure_room_on(need_b, in_use, log, false, None, None).await?;
    Ok((room.cuda.into_iter().next().unwrap_or_default(), turn))
}

/// [`ensure_room`] for an engine that spills to RAM by itself: when no GPU can be given `need_b`,
/// one with `floor_b` free does, if RAM holds the rest. The `bool`: it spilled.
pub async fn ensure_room_spill(
    need_b: u64,
    floor_b: u64,
    in_use: &[String],
    log: Option<&Proc>,
) -> Result<(String, Turn, bool), String> {
    let ask = Ask { need_b, spread: false, planner: None, cards: None, floor_b: Some(floor_b.min(need_b)) };
    let (room, turn) = turn_on(ask, in_use, log).await?;
    let spilled = room.free_b.first().is_some_and(|&f| f < need_b);
    Ok((room.cuda.into_iter().next().unwrap_or_default(), turn, spilled))
}

/// Something holding GPU memory that aipro may release: an own engine's model, else Ollama's.
struct Holder {
    id: String,
    vram_b: u64,
    engine: Option<&'static dyn Engine>,
}

async fn holders() -> Result<Vec<Holder>, String> {
    let ollama = pool()?.ollama_loaded().await;
    let mut out: Vec<Holder> =
        ollama.into_iter().map(|(n, vram_b)| Holder { id: format!("ollama/{n}"), vram_b, engine: None }).collect();
    for &e in engines::engines() {
        let Ok((info, models)) = e.info().await else { continue };
        out.extend(info.loaded.into_iter().map(|id| {
            let vram_b = models.iter().find(|m| m.id == id).and_then(|m| m.need_b).unwrap_or(0);
            Holder { id, vram_b, engine: Some(e) }
        }));
    }
    Ok(out)
}

async fn free(h: &Holder) -> Result<(), String> {
    match h.engine {
        Some(e) => {
            e.unload(&h.id).await;
            Ok(())
        }
        None => pool()?.ollama_unload(h.id.strip_prefix("ollama/").unwrap_or(&h.id)).await,
    }
}

/// Ollama's loaded models, `(name, bytes)` — when it is up.
pub(crate) async fn ollama_loaded() -> Vec<(String, u64)> {
    let s = probe::scan().await;
    let (Some(tags), Some(ps)) = (&s.ollama_tags, &s.ollama_ps) else { return vec![] };
    parse_ollama(tags, ps)
        .into_iter()
        .filter(|m| m.loaded && m.runtime == RuntimeId::Ollama)
        .map(|m| (m.name, m.vram_b))
        .collect()
}

pub(crate) async fn ollama_unload(name: &str) -> Result<(), String> {
    probe::set_loaded(probe::RUNTIMES[0].2, name, false).await
}

fn gb(b: u64) -> String {
    format!("{:.1} GB", b as f64 / GB as f64)
}

/// One round of the referee's decision. Pure.
#[derive(Debug, PartialEq)]
enum Step {
    /// Load on these GPUs (indexes into the cards given), planned or not; `hybrid`: it takes the
    /// hybrid slot.
    Go { on: Vec<usize>, plan: Option<Plan>, hybrid: bool },
    /// Unload this idle holder, then measure again.
    Free(usize),
    /// No room: why, in the referee's words.
    Refuse(String),
}

/// `nv`: the NVIDIA GPUs this load may use; `idle`: holders it may free, `(id, bytes)`;
/// `hybrid`: the model running hybrid. Every `Step` but `Refuse` carries the refusal it would be,
/// were nothing more possible (the last round's).
#[allow(clippy::too_many_arguments)]
fn decide(
    nv: &[Gpu],
    r: &Reserves,
    ram_free_b: u64,
    need_b: u64,
    spread: bool,
    planner: Option<&Planner>,
    idle: &[(String, u64)],
    hybrid: Option<&str>,
    floor_b: Option<u64>,
) -> (Step, String) {
    // A GPU without a monitor goes first: heavy compute on the display one makes the desktop and
    // games stutter. The roomiest first within each kind, so a split fills the headless cards
    // before it touches the monitor's.
    let mut order: Vec<usize> = (0..nv.len()).collect();
    order.sort_by_key(|&i| (nv[i].display, std::cmp::Reverse(free_of(&nv[i], r))));
    let ram = ram_free_b.saturating_sub(RAM_HEAD_B);
    let planned_on = |ids: &[usize]| -> Option<Plan> {
        let room: Vec<u64> = ids.iter().map(|&i| free_of(&nv[i], r)).collect();
        planner.and_then(|p| (p.plan)(&room, ram))
    };
    // All in VRAM wins over a part in RAM; one card beats a split (a split's cross-GPU copies
    // cost speed); a monitor's GPU only when nothing else holds the model. Else the hybrid plan,
    // over every card first (the most in VRAM), one card as its last chance.
    let best = if planner.is_some() {
        let whole = |p: &Plan| !p.hybrid;
        order
            .iter()
            .find_map(|&i| planned_on(&[i]).filter(whole).map(|p| (vec![i], p)))
            .or_else(|| planned_on(&order).filter(whole).map(|p| (order.clone(), p)))
            .or_else(|| planned_on(&order).map(|p| (order.clone(), p)))
            .or_else(|| order.iter().find_map(|&i| planned_on(&[i]).map(|p| (vec![i], p))))
    } else {
        None
    };
    let hw = Hw { gpus: nv.to_vec(), ..aipro_runners::hw::NO_HW };
    let most_free =
        if spread { nv.iter().map(|g| free_of(g, r)).sum() } else { roomiest(&hw, r).map_or(0, |g| free_of(g, r)) };
    // the hybrid model is serving: it stays
    let slot_busy = hybrid.is_some_and(|h| !idle.iter().any(|x| x.0 == h));
    let why = format!(
        "busy: needs {} of GPU memory; {} {} free after reserves{}",
        gb(need_b),
        if spread { "the GPUs have" } else { "the roomiest GPU has" },
        gb(most_free),
        match (planner, hybrid) {
            (None, _) => String::new(),
            (Some(_), Some(h)) if best.is_some() || slot_busy => {
                format!(" — {h} already runs hybrid{}", if slot_busy { " and is busy" } else { "" })
            }
            (Some(p), _)
                if (p.plan)(&order.iter().map(|&i| free_of(&nv[i], r)).collect::<Vec<_>>(), u64::MAX).is_some() =>
            {
                " and RAM cannot hold the rest".into()
            }
            (Some(_), _) => ", too little even with most of it in RAM".into(),
        }
    );
    if let Some((on, p)) = best.as_ref().filter(|(_, p)| !p.hybrid) {
        return (Step::Go { on: on.clone(), plan: Some(p.clone()), hybrid: false }, why);
    }
    if planner.is_none()
        && let Some(on) = place_on(&hw, r, need_b, spread)
    {
        let on = on.iter().filter_map(|g| nv.iter().position(|x| x.id == g.id)).collect();
        return (Step::Go { on, plan: None, hybrid: false }, why);
    }
    // Freeing idle models only when that can help: all of them together make room on the GPUs,
    // or — for a planned model — they hold the hybrid slot or the GPU room even a hybrid load
    // needs. Else a process that is not aipro's holds the rest, and unloading would only cost
    // their next load. A single-card load can only reach one card's usable room: memory summed
    // over the other cards cannot help it, so the holder of a model no card could ever hold stays.
    let reach =
        if planner.is_none() && !spread { nv.iter().map(|g| usable_of(g, r)).max().unwrap_or(0) } else { u64::MAX };
    let after_idle = most_free.saturating_add(idle.iter().map(|h| h.1).sum()).min(reach);
    let helps = after_idle >= need_b || (planner.is_some() && !slot_busy && (best.is_none() || hybrid.is_some()));
    // A spilling load frees them all: the more of it on the GPU, the faster.
    if !idle.is_empty() && (helps || floor_b.is_some()) {
        return (Step::Free(0), why);
    }
    match best {
        Some((on, p)) if hybrid.is_none() => (Step::Go { on, plan: Some(p), hybrid: true }, why),
        _ => {
            let spills = |&i: &usize| {
                let free = free_of(&nv[i], r);
                floor_b.is_some_and(|f| free >= f && ram >= need_b.saturating_sub(free))
            };
            // the roomiest, so the least is in RAM
            match order.iter().copied().filter(spills).max_by_key(|&i| free_of(&nv[i], r)) {
                Some(i) => (Step::Go { on: vec![i], plan: None, hybrid: false }, why),
                None => (Step::Refuse(why.clone()), why),
            }
        }
    }
}

/// The room, the GPUs it is on and what will show there once loaded.
async fn place(ask: Ask<'_, '_>, in_use: &[String], log: Option<&Proc>) -> Result<(Room, Vec<Gpu>, u64), String> {
    let Ask { need_b, spread, planner, cards, floor_b } = ask;
    let pool = pool()?;
    let say = |t: &str| {
        if let Some(p) = log {
            p.say(&format!("[aipro] {t}"));
        }
    };
    let mut why = String::new();
    for _ in 0..6 {
        // Besides this request's own snapshot — stale after a long wait — what live requests hold
        // now: another app's model is never the price of this load.
        let mut skip: Vec<String> = in_use.to_vec();
        for m in pool.in_use() {
            if !skip.contains(&m) {
                skip.push(m);
            }
        }
        let hw = pool.probe().await.hw;
        let reserves = {
            let mut p = POLICY.write().unwrap_or_else(|e| e.into_inner());
            p.hw = hw.clone();
            p.reserves.clone()
        };
        let nv: Vec<Gpu> = hw
            .gpus
            .iter()
            .filter(|g| g.id.starts_with("nvidia:") && cards.is_none_or(|c| c.contains(&g.id)))
            .cloned()
            .collect();
        let mut idle: Vec<Holder> = holders().await?.into_iter().filter(|h| !skip.contains(&h.id)).collect();
        idle.sort_by_key(|h| std::cmp::Reverse(h.vram_b));
        let sizes: Vec<(String, u64)> = idle.iter().map(|h| (h.id.clone(), h.vram_b)).collect();
        let hybrid = lock(&HYBRID).clone();
        let ram = hw.ram_total_b.saturating_sub(hw.ram_used_b);
        let (step, said) = decide(&nv, &reserves, ram, need_b, spread, planner, &sizes, hybrid.as_deref(), floor_b);
        why = said;
        match step {
            Step::Go { on, plan, hybrid } => {
                if hybrid {
                    *lock(&HYBRID) = planner.map(|p| p.id.to_string());
                    say(&format!("{} does not fit the GPUs: hybrid, the rest in RAM", gb(need_b)));
                }
                let on: Vec<Gpu> = on.into_iter().map(|i| nv[i].clone()).collect();
                let free: u64 = on.iter().map(|g| free_of(g, &reserves)).sum();
                if floor_b.is_some() && free < need_b {
                    say(&format!("{} does not fit the {} free on the GPU: the rest in RAM", gb(need_b), gb(free)));
                }
                // what will show on the GPUs: a spilled load shows no more than was free
                let show = plan.as_ref().map_or(need_b.min(free), |p| p.vram_b.iter().sum());
                let room = Room {
                    cuda: on.iter().map(|g| g.id["nvidia:".len()..].to_string()).collect(),
                    free_b: on.iter().map(|g| free_of(g, &reserves)).collect(),
                    plan,
                    ram_b: ram.saturating_sub(RAM_HEAD_B),
                };
                return Ok((room, on, show));
            }
            Step::Free(i) => {
                let h = &idle[i];
                if pool.in_use().contains(&h.id) {
                    continue; // asked for while the cards were read
                }
                say(&format!("freeing {} to make room", h.id));
                unload_why(&h.id, &format!("to make room: {} needed", gb(need_b)));
                free(h).await?;
                hybrid_ended(&h.id);
                // drivers release memory a moment after the process lets go
                tokio::time::sleep(Duration::from_millis(1_500)).await;
            }
            Step::Refuse(why) => return Err(why),
        }
    }
    Err(why)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aipro_runners::llama_plan::Plan;
    use std::path::Path;

    fn gpu(n: u32, total: u64, used: u64) -> Gpu {
        Gpu {
            id: format!("nvidia:{n}"),
            name: String::new(),
            total_b: total * GB,
            used_b: used * GB,
            util: 0.0,
            display: false,
            procs: None,
        }
    }

    /// The card a monitor is on (it keeps 4 GB free by default).
    fn screen(n: u32, total: u64, used: u64) -> Gpu {
        Gpu { display: true, ..gpu(n, total, used) }
    }

    fn plan(hybrid: bool) -> Plan {
        Plan { ngl: 1, n_cpu_moe: 0, split: vec![1], vram_b: vec![GB], ram_b: 0, hybrid }
    }

    const NONE: &[(String, u64)] = &[];

    #[test]
    fn fits_on_the_roomiest_card() {
        let nv = [gpu(0, 24, 20), gpu(1, 24, 4)];
        let (s, _) = decide(&nv, &Reserves::new(), 0, 10 * GB, false, None, NONE, None, None);
        assert_eq!(s, Step::Go { on: vec![1], plan: None, hybrid: false });
        // spread: the fewest cards that hold it together
        let (s, _) = decide(&nv, &Reserves::new(), 0, 22 * GB, true, None, NONE, None, None);
        assert!(matches!(s, Step::Go { ref on, .. } if on.len() == 2), "{s:?}");
    }

    #[test]
    fn a_gpu_without_a_monitor_goes_first_and_one_card_when_it_holds_the_model() {
        // the headless card is the smaller one, but it holds the model: there alone
        let nv = [screen(0, 24, 4), gpu(1, 24, 12)];
        let (s, _) = decide(&nv, &Reserves::new(), 0, 10 * GB, true, None, NONE, None, None);
        assert_eq!(s, Step::Go { on: vec![1], plan: None, hybrid: false });
        // only the display card holds it: one card, not a split
        let nv = [screen(0, 24, 0), gpu(1, 24, 20)];
        let (s, _) = decide(&nv, &Reserves::new(), 0, 18 * GB, true, None, NONE, None, None);
        assert_eq!(s, Step::Go { on: vec![0], plan: None, hybrid: false });
        // two cards are needed: the display one only adds what the other cannot hold
        let nv = [screen(0, 32, 4), gpu(1, 24, 16)];
        let (s, _) = decide(&nv, &Reserves::new(), 0, 30 * GB, true, None, NONE, None, None);
        assert!(matches!(s, Step::Go { ref on, .. } if on == &[1, 0]), "{s:?}");
    }

    #[test]
    fn frees_idle_only_when_that_helps() {
        let nv = [gpu(0, 24, 20)];
        let idle = [("llama/big".to_string(), 12 * GB), ("llama/small".to_string(), 2 * GB)];
        let (s, _) = decide(&nv, &Reserves::new(), 0, 10 * GB, false, None, &idle, None, None);
        assert_eq!(s, Step::Free(0), "the biggest first");
        // all of them together cannot make room: another program holds it — nothing freed
        let (s, why) = decide(&nv, &Reserves::new(), 0, 30 * GB, false, None, &idle, None, None);
        assert_eq!(s, Step::Refuse(why.clone()));
        assert_eq!(why, "busy: needs 30.0 GB of GPU memory; the roomiest GPU has 4.0 GB free after reserves");
        // a reserve counts as taken
        let r = Reserves::from([("nvidia:0".to_string(), 2 * GB)]);
        let (_, why) = decide(&nv, &r, 0, 30 * GB, false, None, NONE, None, None);
        assert!(why.contains("has 2.0 GB free"), "{why}");
    }

    #[test]
    fn a_single_card_load_never_unloads_for_room_no_card_could_hold() {
        // two 24 GB cards, one idle model between them: its memory cannot make either card hold
        // 30 GB, so it stays loaded instead of being unloaded for nothing on each attempt
        let nv = [gpu(0, 24, 0), gpu(1, 24, 0)];
        let idle = [("llama/big".to_string(), 8 * GB)];
        let (s, why) = decide(&nv, &Reserves::new(), 0, 30 * GB, false, None, &idle, None, None);
        assert_eq!(s, Step::Refuse(why));
        // it can hold it together: spread loads still free what they may gain
        let nv = [gpu(0, 24, 18), gpu(1, 24, 18)];
        let (s, _) = decide(&nv, &Reserves::new(), 0, 20 * GB, true, None, &idle, None, None);
        assert_eq!(s, Step::Free(0));
        // and a card that can hold it keeps the idle model's help
        let nv = [gpu(0, 24, 20), gpu(1, 24, 4)];
        let (s, _) = decide(&nv, &Reserves::new(), 0, 22 * GB, false, None, &idle, None, None);
        assert_eq!(s, Step::Free(0));
    }

    #[test]
    fn planned_models_take_a_card_without_a_monitor_first_and_one_card_when_it_holds_them() {
        // both cards hold it whole: the smaller, headless one goes alone
        let whole = |_: &[u64], _: u64| Some(plan(false));
        let p = Planner { id: "llama/a", plan: &whole };
        let nv = [screen(0, 32, 4), gpu(1, 24, 4)];
        let (s, _) = decide(&nv, &Reserves::new(), 64 * GB, 10 * GB, true, Some(&p), NONE, None, None);
        assert_eq!(s, Step::Go { on: vec![1], plan: Some(plan(false)), hybrid: false });
        // only the display card holds it: there, whole — not split with the headless one
        let one_card = |room: &[u64], _: u64| (room.len() == 1 && room[0] >= 18 * GB).then(|| plan(false));
        let p = Planner { id: "llama/a", plan: &one_card };
        let nv = [screen(0, 24, 0), gpu(1, 24, 20)];
        let (s, _) = decide(&nv, &Reserves::new(), 64 * GB, 18 * GB, true, Some(&p), NONE, None, None);
        assert_eq!(s, Step::Go { on: vec![0], plan: Some(plan(false)), hybrid: false });
    }

    #[test]
    fn planned_models_go_hybrid_one_at_a_time() {
        let nv = [gpu(0, 24, 4)];
        let whole = |_: &[u64], _: u64| Some(plan(false));
        let p = Planner { id: "llama/a", plan: &whole };
        let (s, _) = decide(&nv, &Reserves::new(), 64 * GB, 30 * GB, true, Some(&p), NONE, None, None);
        assert_eq!(s, Step::Go { on: vec![0], plan: Some(plan(false)), hybrid: false });
        let split = |_: &[u64], _: u64| Some(plan(true));
        let p = Planner { id: "llama/a", plan: &split };
        let (s, _) = decide(&nv, &Reserves::new(), 64 * GB, 30 * GB, true, Some(&p), NONE, None, None);
        assert_eq!(s, Step::Go { on: vec![0], plan: Some(plan(true)), hybrid: true });
        // the slot is taken and its model serving: refused, saying so
        let (s, why) = decide(&nv, &Reserves::new(), 64 * GB, 30 * GB, true, Some(&p), NONE, Some("llama/b"), None);
        assert!(matches!(s, Step::Refuse(_)));
        assert!(why.ends_with("— llama/b already runs hybrid and is busy"), "{why}");
        // the slot's model is idle: it goes first
        let idle = [("llama/b".to_string(), 8 * GB)];
        let (s, _) = decide(&nv, &Reserves::new(), 64 * GB, 30 * GB, true, Some(&p), &idle, Some("llama/b"), None);
        assert_eq!(s, Step::Free(0));
    }

    #[test]
    fn planner_refusals_name_the_cause() {
        let nv = [gpu(0, 24, 4)];
        let never = |_: &[u64], _: u64| None;
        let p = Planner { id: "llama/a", plan: &never };
        let (_, why) = decide(&nv, &Reserves::new(), 0, 30 * GB, true, Some(&p), NONE, None, None);
        assert!(why.ends_with("free after reserves, too little even with most of it in RAM"), "{why}");
        let ram_short = |_: &[u64], ram: u64| (ram == u64::MAX).then(|| plan(true));
        let p = Planner { id: "llama/a", plan: &ram_short };
        let (s, why) = decide(&nv, &Reserves::new(), GB, 30 * GB, true, Some(&p), NONE, None, None);
        assert!(matches!(s, Step::Refuse(_)));
        assert!(why.ends_with("the GPUs have 20.0 GB free after reserves and RAM cannot hold the rest"), "{why}");
    }

    #[test]
    fn a_spilling_load_takes_what_is_free_and_ram_the_rest() {
        let nv = [gpu(0, 24, 18), gpu(1, 24, 14)];
        let go = |ram, floor, idle: &[(String, u64)]| {
            decide(&nv, &Reserves::new(), ram, 20 * GB, false, None, idle, None, floor).0
        };
        // the roomiest card, 10 GB there and 10 GB in RAM
        assert_eq!(go(64 * GB, Some(6 * GB), NONE), Step::Go { on: vec![1], plan: None, hybrid: false });
        // idle models go first
        assert_eq!(go(64 * GB, Some(6 * GB), &[("llama/a".into(), GB)]), Step::Free(0));
        // RAM too short, the GPU under the floor, or an engine that cannot spill
        assert!(matches!(go(10 * GB, Some(6 * GB), NONE), Step::Refuse(_)));
        assert!(matches!(go(64 * GB, Some(12 * GB), NONE), Step::Refuse(_)));
        assert!(matches!(go(64 * GB, None, NONE), Step::Refuse(_)));
    }

    #[test]
    fn the_hybrid_slot_ends_only_for_its_model() {
        *lock(&HYBRID) = Some("llama/h".into());
        hybrid_ended("llama/other");
        assert_eq!(lock(&HYBRID).as_deref(), Some("llama/h"));
        hybrid_ended("llama/h");
        assert_eq!(*lock(&HYBRID), None);
    }

    /// A cancelled load's turn: dropped with its load, it must end only once the load's process
    /// is gone — else the next load measures the memory the dying one still holds as free.
    #[tokio::test]
    async fn a_dropped_turn_lasts_until_its_process_is_gone() {
        let dir = std::env::temp_dir().join(format!("aipro-turn-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir); // a failed run before this one
        let p = Proc::new("turn", &dir, None);
        p.start("/bin/sleep", &["300"], aipro_io::proc::Spawn::default()).await.unwrap();
        let pid = p.pid();
        let (ended, waited) = oneshot::channel();
        let turn = Turn { ended: Some(ended), proc: None }.holds(p.clone());
        drop(turn); // the caller hung up mid-load
        let over = tokio::time::timeout(Duration::from_secs(10), waited).await;
        assert!(over.is_ok(), "the turn never ended");
        let left = Path::new(&format!("/proc/{pid}")).exists();
        if left {
            // SAFETY: this test's own process.
            unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
        }
        assert!(!left, "the turn ended before the process was gone");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

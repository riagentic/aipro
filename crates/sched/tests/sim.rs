//! tests/sim.test.ts with tools/sim.ts: the scheduler on fake time — aipro's rules (as the broker
//! calls them) against plain FIFO, in scenarios from a 4-hour video to alternating models.
//!
//! The machine: one pool of GPU memory; a model loads in its load time and serves up to `par`
//! requests at once. Room is made as room.server makes it: idle models not protected, largest
//! first, only when that is enough — and only for a model about to load. Nothing unloads on a
//! timer. Times are whole ms (TS: the random scenarios' are fractional; rounded here).
mod common;

use aipro_contract::Req;
use aipro_contract::Status::{Active, Done, Queued};
use aipro_sched::priority::{NO_SHARE, Policy, Share, charged, protected_models, start_gate};
use aipro_sched::schedule::Facts;
use common::req;
use std::collections::BTreeMap;
use std::rc::Rc;

const S: u64 = 1_000;
const MIN: u64 = 60 * S;
const GB: u64 = 1_000_000_000;

struct M {
    size_b: u64,
    load_ms: u64,
    par: usize,
}

/// What the app asks once this is answered (given the answer's end).
type Then = Rc<dyn Fn(u64) -> Vec<Ask>>;

#[derive(Clone)]
struct Ask {
    at: u64,
    app: &'static str,
    model: &'static str,
    run_ms: u64,
    then: Option<Then>,
}

struct Scenario {
    name: String,
    mem_b: u64,
    /// The user's order.
    apps: &'static [&'static str],
    models: BTreeMap<&'static str, M>,
    asks: Vec<Ask>,
}

#[derive(Clone, Copy, PartialEq)]
enum Rules {
    Aipro,
    Fifo,
}

struct Outcome {
    n: usize,
    mean_s: f64,
    loads: u32,
}

struct World<'a> {
    sc: &'a Scenario,
    rules: Rules,
    p: Policy,
    sh: Share,
    reqs: Vec<Req>,
    /// Per request: its run time and what follows it.
    runs: Vec<(u64, Option<Then>)>,
    /// Model → its load is done; in load order.
    live: Vec<(&'static str, u64)>,
    loads: u32,
    now: u64,
}

impl World<'_> {
    fn facts(&self) -> Facts {
        let by = |f: fn(&M) -> u64| self.sc.models.iter().map(|(k, m)| (k.to_string(), f(m))).collect();
        Facts {
            loaded: self.live.iter().map(|(k, _)| k.to_string()).collect(),
            size_b: by(|m| m.size_b),
            load_ms: by(|m| m.load_ms),
            loaded_at: self.live.iter().map(|&(k, t)| (k.to_string(), t)).collect(),
        }
    }
    fn used(&self) -> u64 {
        self.live.iter().map(|(k, _)| self.sc.models[k].size_b).sum()
    }
    fn active_on(&self, m: &str) -> usize {
        self.reqs.iter().filter(|r| r.model == m && r.status == Active).count()
    }
    fn live_at(&self, m: &str) -> Option<u64> {
        self.live.iter().find(|(k, _)| *k == m).map(|&(_, t)| t)
    }

    /// Starts request `i` if the rules and the memory let it.
    fn start(&mut self, i: usize, queued: &[usize]) -> bool {
        let r = &self.reqs[i];
        let m = &self.sc.models[r.model.as_str()];
        let is_live = self.live_at(&r.model).is_some();
        match self.rules {
            Rules::Fifo if queued[0] != i || self.active_on(&r.model) >= m.par => return false,
            Rules::Aipro
                if start_gate(&self.p, &self.sh, r.into(), &self.reqs, is_live, m.par, self.now, &self.facts())
                    .is_some() =>
            {
                return false;
            }
            _ => {}
        }
        if !is_live {
            let keep: Vec<String> = match self.rules {
                Rules::Fifo => self.reqs.iter().filter(|x| x.status == Active).map(|x| x.model.clone()).collect(),
                Rules::Aipro => protected_models(r.into(), &self.reqs, &[], self.now, &self.facts()),
            };
            let mut idle: Vec<&'static str> = self
                .live
                .iter()
                .map(|&(k, _)| k)
                .filter(|k| !keep.iter().any(|x| x == k) && self.active_on(k) == 0)
                .collect();
            idle.sort_by_key(|k| std::cmp::Reverse(self.sc.models[k].size_b));
            let room = self.sc.mem_b - self.used() + idle.iter().map(|k| self.sc.models[k].size_b).sum::<u64>();
            if room < m.size_b {
                return false;
            }
            let (size_b, load_ms) = (m.size_b, m.load_ms);
            let model = self.sc.models.keys().copied().find(|k| *k == r.model).expect("a scenario model");
            while self.sc.mem_b - self.used() < size_b {
                let k = idle.remove(0);
                self.live.retain(|(x, _)| *x != k);
            }
            self.live.push((model, self.now + load_ms));
            self.loads += 1;
        }
        let ready = self.live_at(&self.reqs[i].model).expect("loading or loaded");
        let r = &mut self.reqs[i];
        r.status = Active;
        r.end = self.now.max(ready) + self.runs[i].0;
        let app = r.app.clone();
        let waiting: Vec<&str> = queued.iter().map(|&q| self.reqs[q].app.as_str()).collect();
        self.sh = charged(&self.sh, &self.p, &app, &waiting);
        true
    }
}

fn simulate(sc: &Scenario, rules: Rules) -> Outcome {
    let p = Policy { order: sc.apps.iter().map(|a| a.to_string()).collect(), paused: vec![], solo: None };
    let mut w = World { sc, rules, p, sh: NO_SHARE, reqs: vec![], runs: vec![], live: vec![], loads: 0, now: 0 };
    let mut pending = sc.asks.clone();
    for _ in 0..1_000_000 {
        let due;
        (due, pending) = pending.into_iter().partition(|a| a.at <= w.now);
        for a in due {
            w.reqs.push(req(&format!("r{}", w.reqs.len()), a.app, a.model, Queued, 0, a.at));
            w.runs.push((a.run_ms, a.then));
        }
        for i in 0..w.reqs.len() {
            if w.reqs[i].status == Active && w.reqs[i].end <= w.now {
                w.reqs[i].status = Done;
                if let Some(then) = &w.runs[i].1 {
                    pending.extend(then(w.reqs[i].end));
                }
            }
        }
        // one start at a time, each seeing the last (the broker's turn)
        loop {
            let mut queued: Vec<usize> = (0..w.reqs.len()).filter(|&i| w.reqs[i].status == Queued).collect();
            queued.sort_by_key(|&i| w.reqs[i].at);
            if !queued.iter().any(|&i| w.start(i, &queued)) {
                break;
            }
        }
        // rules that change with time alone: the broker re-checks every 2 s
        let recheck = w.reqs.iter().any(|r| r.status == Queued).then_some(w.now + 2 * S);
        let next = pending
            .iter()
            .map(|a| a.at)
            .chain(w.reqs.iter().filter(|r| r.status == Active).map(|r| r.end))
            .chain(recheck)
            .filter(|&t| t > w.now)
            .min();
        let Some(next) = next else { break };
        w.now = next;
    }
    let waits: Vec<f64> = (0..w.reqs.len())
        .filter(|&i| w.reqs[i].status == Done)
        .map(|i| (w.reqs[i].end - w.runs[i].0 - w.reqs[i].at) as f64 / S as f64)
        .collect();
    Outcome { n: waits.len(), mean_s: (waits.iter().sum::<f64>() / waits.len().max(1) as f64).round(), loads: w.loads }
}

// ── scenarios ─────────────────────────────────────────────────────────

/// A text model: 10 s per GB to load, 4 requests at once.
fn llm(gb: u64) -> M {
    M { size_b: gb * GB, load_ms: gb * 10 * S, par: 4 }
}
/// A media model: one job at a time.
fn media(gb: u64, load_s: u64) -> M {
    M { size_b: gb * GB, load_ms: load_s * S, par: 1 }
}

/// Seeded random: every rule set sees the same arrivals.
fn rng(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = (s * 1_664_525 + 1_013_904_223) % (1 << 32);
        s as f64 / (1u64 << 32) as f64
    }
}
fn expo(r: &mut impl FnMut() -> f64, mean: f64) -> f64 {
    -(1.0 - r()).ln() * mean
}

/// An app that asks `n` times, each `think` after the last answer.
fn ask_loop(
    app: &'static str,
    model: fn(usize) -> &'static str,
    run_ms: u64,
    think: u64,
    n: usize,
    at: u64,
) -> Vec<Ask> {
    fn ask(
        app: &'static str,
        model: fn(usize) -> &'static str,
        run_ms: u64,
        think: u64,
        n: usize,
        i: usize,
        at: u64,
    ) -> Ask {
        let then: Option<Then> = (i + 1 < n)
            .then(|| Rc::new(move |end| vec![ask(app, model, run_ms, think, n, i + 1, end + think)]) as Then);
        Ask { at, app, model: model(i), run_ms, then }
    }
    vec![ask(app, model, run_ms, think, n, 0, at)]
}

fn burst(n: usize, every: u64, app: &'static str, model: fn(usize) -> &'static str, run_ms: u64, at: u64) -> Vec<Ask> {
    (0..n).map(|i| Ask { at: at + i as u64 * every, app, model: model(i), run_ms, then: None }).collect()
}

fn mix(seed: u64) -> Scenario {
    let mut r = rng(seed);
    let models = BTreeMap::from([("A", llm(6)), ("B", llm(14)), ("C", llm(20)), ("D", media(18, 40))]);
    let ks = ["A", "B", "C", "D"];
    let mut t = 0.0;
    let asks = (0..150)
        .map(|_| {
            t += expo(&mut r, (15 * S) as f64);
            let k = ks[(r().powf(1.5) * ks.len() as f64) as usize]; // A most, D least
            let app = ["a", "b", "c"][(r() * 3.0) as usize];
            let run = if k == "D" { expo(&mut r, (60 * S) as f64) } else { expo(&mut r, (6 * S) as f64) };
            Ask { at: t.round() as u64, app, model: k, run_ms: run.round() as u64, then: None }
        })
        .collect();
    Scenario {
        name: format!("random: 4 models, 3 apps, overloaded (seed {seed})"),
        mem_b: 30 * GB,
        apps: &["a", "b", "c"],
        models,
        asks,
    }
}

fn ab(i: usize) -> &'static str {
    if i % 2 == 1 { "B" } else { "A" }
}

fn scenarios() -> Vec<Scenario> {
    let sc = |name: &str, apps, models: Vec<(&'static str, M)>, asks| Scenario {
        name: name.into(),
        mem_b: 30 * GB,
        apps,
        models: models.into_iter().collect(),
        asks,
    };
    let solo = |app, model, run_ms| Ask { at: 0, app, model, run_ms, then: None };
    vec![
        sc(
            "burst: A, B, A, B … ×10, one fits at a time",
            &["x"],
            vec![("A", llm(20)), ("B", llm(20))],
            burst(10, S, "x", ab, 5 * S, 0),
        ),
        sc(
            "ping-pong: one app alternates A/B, awaiting each",
            &["x"],
            vec![("A", llm(20)), ("B", llm(20))],
            ask_loop("x", ab, 5 * S, 2 * S, 20, 0),
        ),
        sc(
            "chat joins a running translate flood, no room for both",
            &["chat", "batch"],
            vec![("C", llm(8)), ("T", llm(25))],
            [burst(300, 100, "batch", |_| "T", 10 * S, 0), ask_loop("chat", |_| "C", 3 * S, 20 * S, 20, MIN)].concat(),
        ),
        sc(
            "big A every 30 s (app x), small B every 5 min (app y)",
            &["x", "y"],
            vec![("A", llm(20)), ("B", llm(12))],
            [ask_loop("x", |_| "A", 5 * S, 30 * S, 60, 0), burst(6, 5 * MIN, "y", |_| "B", 3 * S, 5 * MIN)].concat(),
        ),
        sc(
            "4 h colorize, chat every 2 min beside it",
            &["chat", "video"],
            vec![("V", media(20, 30)), ("C", llm(8))],
            [vec![solo("video", "V", 240 * MIN)], ask_loop("chat", |_| "C", 3 * S, 2 * MIN, 30, 10 * S)].concat(),
        ),
        sc(
            "4 h video, chat does not fit beside it: waits, never ends it",
            &["chat", "video"],
            vec![("V", media(24, 30)), ("C", llm(12))],
            [vec![solo("video", "V", 240 * MIN)], ask_loop("chat", |_| "C", 3 * S, 2 * MIN, 10, 10 * S)].concat(),
        ),
        mix(1),
        mix(2),
        mix(3),
        sc(
            "two apps flood one model: turns 2:1",
            &["hi", "lo"],
            vec![("A", llm(8))],
            ["hi", "lo"].iter().flat_map(|&app| burst(60, 10, app, |_| "A", 4 * S, 0)).collect(),
        ),
    ]
}

/// The rules never lose to plain FIFO: no more waiting (5% slack for ties decided by arrival
/// jitter), no more loads, and every request answered.
#[test]
fn sim_aipro_never_loses_to_fifo() {
    for sc in scenarios() {
        let (ours, fifo) = (simulate(&sc, Rules::Aipro), simulate(&sc, Rules::Fifo));
        let name = &sc.name;
        assert!(ours.n == fifo.n, "{name}: answered {} of {}", ours.n, fifo.n);
        assert!(
            ours.mean_s <= fifo.mean_s * 1.05 + 1.0,
            "{name}: mean wait {} s vs FIFO {} s",
            ours.mean_s,
            fifo.mean_s
        );
        assert!(ours.loads <= fifo.loads, "{name}: loads {} vs FIFO {}", ours.loads, fifo.loads);
    }
}

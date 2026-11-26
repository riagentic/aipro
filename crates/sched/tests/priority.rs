//! tests/priority.test.ts
mod common;

use aipro_contract::Status::{Active, Done, Queued};
use aipro_sched::priority::*;
use aipro_sched::schedule::{Facts, grace_ms, guess_load_ms};
use common::{lease, req};
use std::collections::BTreeMap;

/// TS: 1_000_000 — later here, so "10 turns ago" is not before 0 (ms are u64).
const NOW: u64 = 10_000_000;
const GB: u64 = 1_000_000_000;

fn p() -> Policy {
    Policy { order: vec!["hi".into(), "mid".into(), "lo".into()], paused: vec![], solo: None }
}
fn strs(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|x| x.to_string()).collect()
}
/// A loaded (8 GB: G = 80 + 2 s), B cold (4 GB: G = 42 s).
fn f() -> Facts {
    Facts {
        loaded: strs(&["A"]),
        size_b: BTreeMap::from([("A".into(), 8 * GB), ("B".into(), 4 * GB)]),
        ..Facts::default()
    }
}
fn g() -> u64 {
    grace_ms(&f(), "A") as u64
}
fn asker<'a>(app: &'a str, model: &'a str, at: u64) -> Waiting<'a> {
    Waiting { id: "me", app, model, at, boost: None }
}

#[test]
fn rank_of_solo_first_then_the_order_unknown_apps_last() {
    assert_eq!([rank_of(&p(), "hi"), rank_of(&p(), "lo"), rank_of(&p(), "new")], [0, 2, 3]);
    assert_eq!(rank_of(&Policy { solo: Some("lo".into()), ..p() }, "lo"), -1);
}

#[test]
fn paused_why_pause_solo_and_solo_overrides_its_own_pause() {
    assert_eq!(paused_why(&Policy { paused: strs(&["mid"]), ..p() }, "mid").as_deref(), Some("paused in aipro"));
    assert_eq!(
        paused_why(&Policy { solo: Some("lo".into()), ..p() }, "hi").as_deref(),
        Some("aipro serves only lo right now")
    );
    assert_eq!(paused_why(&Policy { solo: Some("lo".into()), paused: strs(&["lo"]), ..p() }, "lo"), None);
    assert_eq!(paused_why(&p(), "hi"), None);
}

#[test]
fn moved_one_place_up_or_down_clamped_at_the_ends() {
    let o = p().order;
    assert_eq!(moved(&o, "lo", -1), strs(&["hi", "lo", "mid"]));
    assert_eq!(moved(&o, "hi", -1), o);
    assert_eq!(moved(&o, "nope", 1), o);
}

#[test]
fn grace_10_s_per_gb_until_a_load_is_measured_plus_the_unload() {
    assert_eq!(guess_load_ms(8 * GB), 80_000.0);
    assert_eq!(g(), 82_000);
    assert_eq!(grace_ms(&Facts { load_ms: BTreeMap::from([("A".into(), 30_000)]), ..f() }, "A"), 32_000.0);
}

#[test]
fn r1_a_running_model_is_never_taken_whoever_asks() {
    let reqs = [req("1", "lo", "A", Active, 0, 0), req("me", "hi", "B", Queued, 0, 0)];
    assert_eq!(protected_models(asker("hi", "B", NOW - 10 * g()), &reqs, &[], NOW, &f()), strs(&["A"]));
}

#[test]
fn r3_an_idle_model_is_kept_g_after_another_app_used_it() {
    let used = |ago: u64| [req("1", "lo", "A", Done, NOW - ago, 0)];
    let me = asker("hi", "B", NOW);
    // another app used it just now, I just asked: kept
    assert_eq!(protected_models(me, &used(1_000), &[], NOW, &f()), strs(&["A"]));
    // idle longer than G: free
    assert_eq!(protected_models(me, &used(g()), &[], NOW, &f()), strs(&[]));
    // I have waited G: free
    assert_eq!(protected_models(Waiting { at: NOW - g(), ..me }, &used(1_000), &[], NOW, &f()), strs(&[]));
    // my own last use holds nothing against me: I moved on (ping-pong)
    assert_eq!(protected_models(asker("lo", "B", NOW), &used(1_000), &[], NOW, &f()), strs(&[]));
    // another app's lease beat counts as use; a model is never kept from itself
    assert_eq!(protected_models(me, &[], &[lease("lo", "A", NOW - 1_000)], NOW, &f()), strs(&["A"]));
    assert_eq!(protected_models(asker("hi", "A", NOW), &used(1_000), &[], NOW, &f()), strs(&[]));
}

#[test]
fn r2_the_loaded_model_serves_its_requests_first_whatever_their_place() {
    // queue: B (cold) asked first, then A, A — the A requests go now
    let queue = [
        req("b1", "hi", "B", Queued, 0, NOW - 5_000),
        req("a1", "lo", "A", Queued, 0, NOW - 4_000),
        req("a2", "lo", "A", Queued, 0, NOW - 3_000),
    ];
    let gate = |i: usize, loaded| start_gate(&p(), &NO_SHARE, (&queue[i]).into(), &queue, loaded, 4, NOW, &f());
    assert_eq!(gate(1, true), None);
    assert_eq!(gate(2, true), None);
    // B is not refused: it loads beside A if it fits, else waits for room
    assert_eq!(gate(0, false), None);
}

#[test]
fn r3_a_turn_is_3_g_counted_from_the_load() {
    let me = Waiting { id: "a", app: "hi", model: "A", at: NOW, boost: None };
    let t = 3 * g();
    let b = |ago: u64| [req("b", "lo", "B", Queued, 0, NOW - ago)];
    let fa = |loaded_ago: u64| Facts { loaded_at: BTreeMap::from([("A".into(), NOW - loaded_ago)]), ..f() };
    let gate = |p: &Policy, ago, loaded_ago| start_gate(p, &NO_SHARE, me, &b(ago), true, 4, NOW, &fa(loaded_ago));
    assert_eq!(gate(&p(), t - 1, t), None);
    assert_eq!(gate(&p(), t, t).as_deref(), Some("A finishes its turn: B has waited 246 s"));
    // B waited long, but A only just came in: A gets its whole turn
    assert_eq!(gate(&p(), 10 * t, g()), None);
    // a paused app's request holds no one up
    assert_eq!(gate(&Policy { paused: strs(&["lo"]), ..p() }, t, t), None);
}

#[test]
fn start_gate_slots_among_cold_models_the_queue_head_loads_first() {
    let me = Waiting { id: "me", app: "mid", model: "C", at: 5, boost: None };
    let gate = |me, reqs: &[_]| start_gate(&p(), &NO_SHARE, me, reqs, false, 4, NOW, &f());
    assert_eq!(
        start_gate(&p(), &NO_SHARE, me, &[req("1", "lo", "C", Active, 0, 0)], false, 1, NOW, &f()).as_deref(),
        Some("C is serving 1 requests")
    );
    let cold = |app, at| [req("q", app, "B", Queued, 0, at)];
    // same turn, same rank or above: by rank, then arrival
    assert_eq!(gate(me, &cold("hi", 9)).as_deref(), Some("waiting: B loads first (asked first)"));
    assert_eq!(gate(me, &cold("lo", 1)), None);
    // the user's move-up beats rank
    assert_eq!(gate(Waiting { boost: Some(1), ..me }, &cold("hi", 1)), None);
    // same model waiting is no obstacle when a slot is free
    assert_eq!(gate(me, &[req("q", "hi", "C", Queued, 0, 1)]), None);
}

/// Apps flood one loaded model with one slot; `gone(app, t)`: that app has nothing waiting at
/// start t. Who gets each start, via start_gate.
fn flood(order: &[&str], starts: u64, gone: impl Fn(&str, u64) -> bool) -> BTreeMap<String, u64> {
    let p = Policy { order: strs(order), paused: vec![], solo: None };
    let loaded_m = Facts { loaded: strs(&["M"]), ..Facts::default() };
    let mut sh = NO_SHARE;
    let mut got = BTreeMap::new();
    for t in 1..=starts {
        let reqs: Vec<_> =
            order.iter().filter(|a| !gone(a, t)).map(|a| req(&format!("{a}{t}"), a, "M", Queued, 0, t)).collect();
        let go: Vec<_> = reqs
            .iter()
            .filter(|r| start_gate(&p, &sh, (*r).into(), &reqs, true, 1, NOW, &loaded_m).is_none())
            .collect();
        assert_eq!(go.len(), 1, "exactly one request takes the slot");
        let app = &go[0].app;
        sh = charged(&sh, &p, app, &reqs.iter().map(|r| r.app.as_str()).collect::<Vec<_>>());
        *got.entry(app.clone()).or_default() += 1;
    }
    got
}

fn counts(xs: &[(&str, u64)]) -> BTreeMap<String, u64> {
    xs.iter().map(|&(k, v)| (k.to_string(), v)).collect()
}

#[test]
fn share_flooding_apps_take_turns_2_to_1_down_the_order_nobody_starves() {
    assert_eq!(flood(&["hi", "lo"], 30, |_, _| false), counts(&[("hi", 20), ("lo", 10)]));
    assert_eq!(flood(&["hi", "mid", "lo"], 70, |_, _| false), counts(&[("hi", 40), ("mid", 20), ("lo", 10)]));
    // an idle app in between does not widen the gap: lo is then next below hi
    assert_eq!(flood(&["hi", "mid", "lo"], 30, |a, _| a == "mid"), counts(&[("hi", 20), ("lo", 10)]));
}

#[test]
fn share_an_app_back_from_idle_gets_its_share_not_a_burst() {
    // lo is away for starts 11–40, while hi runs alone
    let got = flood(&["hi", "lo"], 70, |a, t| a == "lo" && t > 10 && t <= 40);
    // 10 shared (2:1 → ~7/3), 30 hi alone, 30 shared again (20/10)
    assert_eq!(got["lo"], 3 + 10);
}

//! The live pick context — one definition for the broker (real decisions) and the UI (the ★ default
//! it shows), so the two can never disagree. The pool's state comes in as arguments.

use std::collections::BTreeMap;

use aipro_contract::{LIVE, Need, Quality, Req, Task, TaskId};
use aipro_runners::hw::{Hw, Reserves, vram_free, vram_usable};

use crate::defaults::defaults;
use crate::models::Model;
use crate::pick::{Ctx, pick, tier_of};

pub const MAX_PARALLEL: usize = 4;

/// The pick context of the pool's `models`, `hw`, `reserves` and the user's `preferred`, with `reqs`
/// counted as each model's live requests.
pub fn ctx_of<'a>(
    models: &'a [Model],
    hw: &Hw,
    reserves: &Reserves,
    preferred: &BTreeMap<TaskId, String>,
    reqs: &[Req],
    max_parallel: usize,
) -> Ctx<'a> {
    let mut busy = BTreeMap::new();
    for r in reqs.iter().filter(|r| LIVE.contains(&r.status)) {
        *busy.entry(r.model.clone()).or_default() += 1;
    }
    Ctx {
        models,
        vram_total_b: vram_usable(hw, reserves),
        vram_free_b: vram_free(hw, reserves),
        ram_free_b: hw.ram_total_b.saturating_sub(hw.ram_used_b),
        busy,
        preferred: defaults(preferred),
        max_parallel,
    }
}

/// What a plain `{ task }` request gets on this machine (busy ignored: a default is a default even
/// while it works).
pub fn default_for<'a>(ctx: &Ctx<'a>, task: Task) -> Option<&'a Model> {
    pick(&Need { task: Some(task), ..Need::default() }, &ctx.calm()).ok().map(|p| p.model)
}

/// The default per quality this machine reaches for a task.
pub fn defaults_for(ctx: &Ctx, task: Task) -> BTreeMap<Quality, String> {
    let calm = ctx.calm();
    Quality::ALL
        .iter()
        .filter_map(|&quality| {
            let p = pick(&Need { task: Some(task), quality: Some(quality), ..Need::default() }, &calm).ok()?;
            (tier_of(p.model, task) >= quality).then(|| (quality, p.model.id.clone()))
        })
        .collect()
}

//! Where the cells meet, outside their methods: each one's handle for the futures and effects
//! that call it, the pool's facts handed to the broker as calls, the engines' view of the pool,
//! and the broker as the OpenAI-compatible address uses it.
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, RwLock};

use aio::Handle;
use aio::http::Presence;
use aio::serde_json::{Value, json};
use aipro_contract::{Chunk, ModelInfo, Need, Request, Response, TaskId};
use aipro_engines::BoxFut;
use aipro_io::openai_server::BoxFuture;
use aipro_runners::llama_plan::Fit;

use crate::broker::{Broker, BrokerCalls, PoolFacts};
use crate::pool::{Pool, PoolCalls};
use crate::runs;

static CELLS: RwLock<Option<(Handle<Pool>, Handle<Broker>)>> = RwLock::new(None);

pub fn pool() -> Option<Handle<Pool>> {
    CELLS.read().unwrap_or_else(|e| e.into_inner()).as_ref().map(|c| c.0.clone())
}

pub fn broker() -> Option<Handle<Broker>> {
    CELLS.read().unwrap_or_else(|e| e.into_inner()).as_ref().map(|c| c.1.clone())
}

/// The broker's facts of `p`.
fn facts_of(p: &Pool) -> PoolFacts {
    PoolFacts {
        at: p.at,
        models: Arc::new(p.models.clone()),
        hw: p.hw.clone(),
        reserves: p.reserves.clone(),
        preferred: p.preferred.clone(),
        loaded_at: p.loaded_at.clone(),
        endpoints: p.runtimes.iter().map(|r| (r.id.clone(), r.endpoint.clone())).collect(),
    }
}

/// Wire the cells: the futures reach them here, the engines read the pool through them, and
/// the broker hears every change of the pool's facts (its models as they change, the hardware
/// alone when only it changed: the log keeps each call's arguments).
pub fn wire(pool: &Handle<Pool>, broker: &Handle<Broker>) {
    *CELLS.write().unwrap_or_else(|e| e.into_inner()) = Some((pool.clone(), broker.clone()));
    aipro_engines::set_pool(Arc::new(EnginesPool));
    let said = Mutex::new(PoolFacts::default());
    let b = broker.clone();
    let tell = move |p: &Pool| {
        let mut was = said.lock().unwrap_or_else(|e| e.into_inner());
        let now = facts_of(p);
        let same = |a: &PoolFacts| PoolFacts { at: 0, hw: now.hw.clone(), reserves: now.reserves.clone(), ..a.clone() };
        if same(&was) != same(&now) {
            _ = b.see_pool(now.clone());
        } else if *was != now {
            _ = b.see_hw(now.at, now.hw.clone(), now.reserves.clone());
        }
        *was = now;
    };
    tell(&pool.state());
    pool.listen(move |p| tell(p));
}

/// The pool as the engines read it.
struct EnginesPool;

impl aipro_engines::Pool for EnginesPool {
    fn fit(&self, model: &str) -> Option<Fit> {
        pool()?.state().fits.get(model).cloned()
    }
    fn remember_fit(&self, model: &str, fit: Option<Fit>) {
        if let Some(p) = pool() {
            _ = p.remember_fit(model.into(), fit);
        }
    }
    fn probe(&self) -> BoxFut<'_, aipro_io::probe::Probed> {
        Box::pin(crate::pool::hardware())
    }
    fn caps(&self) -> Vec<(String, String)> {
        crate::pool::CAPS.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
    /// The models live requests hold now: a request that queued for minutes carries its snapshot
    /// from before another app's load.
    fn in_use(&self) -> Vec<String> {
        let Some(b) = broker() else { return vec![] };
        b.state().reqs.iter().filter(|r| crate::broker::live(r)).map(|r| r.model.clone()).collect()
    }
}

/// Each app's open links, and how many times its last one closed.
static LINKS: LazyLock<Mutex<HashMap<String, (u32, u64)>>> = LazyLock::new(Mutex::default);

/// Whether link `p` closing was its app's last: a restarting app's new link opens before its old
/// one closes, and one process of an app may go while another stays.
pub fn last_link(p: &Presence) -> bool {
    let mut links = LINKS.lock().unwrap_or_else(|e| e.into_inner());
    let (open, closed) = links.entry(p.user.clone()).or_default();
    *open = if p.online { *open + 1 } else { open.saturating_sub(1) };
    let last = *open == 0;
    *closed += u64::from(last);
    last
}

/// How long a gone app has to come back before its queued requests are cancelled.
pub const BACK_MS: u64 = 60_000;

/// `app`'s last link just closed: whether it is still gone `ms` later. False too when it came back
/// and went again meanwhile: that close has its own wait.
pub async fn stays_gone(app: &str, ms: u64) -> bool {
    let now = || LINKS.lock().unwrap_or_else(|e| e.into_inner()).get(app).copied().unwrap_or_default();
    let was = now();
    tokio::time::sleep(std::time::Duration::from_millis(ms)).await;
    was.0 == 0 && now() == was
}

/// [`runs::unheard`] as it drops.
struct Forget(String);

impl Drop for Forget {
    fn drop(&mut self) {
        runs::unheard(&self.0);
    }
}

/// The broker as the OpenAI-compatible address calls it: an ask as app `who`, its pieces as
/// they come.
pub struct OpenAi;

impl aipro_io::openai_server::Broker for OpenAi {
    fn ask(
        &self,
        who: String,
        need: Need,
        mut req: Request,
        mut chunk: Box<dyn FnMut(Chunk) + Send>,
    ) -> BoxFuture<Result<Response, String>> {
        Box::pin(async move {
            let b = broker().ok_or("aipro's broker is not up")?;
            let id = req.id.get_or_insert_with(|| aio::uuid_v4().to_string()).clone();
            // however it ends, dropped midway too: no listener stays behind
            let _gone = Forget(id.clone());
            let mut pieces = runs::subscribe(&id);
            let (need, req) = (json!(need), json!(req));
            let mut answer = b.ask(who, need, req, None).map_err(|e| e.why)?;
            let end = loop {
                tokio::select! {
                    end = &mut answer => break end,
                    Some(c) = pieces.recv() => chunk(c),
                }
            };
            while let Ok(c) = pieces.try_recv() {
                chunk(c);
            }
            end.map_err(|e| e.why)
        })
    }
    fn cancel(&self, id: String) {
        if let Some(b) = broker() {
            _ = b.cancel(id);
        }
    }
    fn models(&self, task: TaskId) -> BoxFuture<Result<Vec<ModelInfo>, String>> {
        Box::pin(async move {
            let b = broker().ok_or("aipro's broker is not up")?;
            b.models(Some(Value::from(task.as_str()))).map_err(|e| e.why)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn link(user: &str, online: bool) -> Presence {
        Presence { online, user: user.into(), from: String::new() }
    }

    /// A restarting app opens its new link before its old one closes, and one app may run two
    /// processes: only its last close is "last" — else the door drops the app, and the request it
    /// just started, as it comes back.
    #[test]
    fn the_last_link_of_an_app_is_its_last() {
        assert!(!last_link(&link("a@m", true)));
        assert!(!last_link(&link("a@m", true)), "a second process of the same app");
        assert!(!last_link(&link("a@m", false)), "one of the two went");
        assert!(last_link(&link("a@m", false)));
        // another app's links are its own
        assert!(!last_link(&link("b@m", true)));
        assert!(last_link(&link("b@m", false)), "nothing of a@m's is open");
        // a fresh link after the last is a restart, not a leftover
        assert!(!last_link(&link("a@m", true)));
        assert!(last_link(&link("a@m", false)));
    }

    #[tokio::test]
    async fn an_app_back_in_time_is_not_gone() {
        last_link(&link("c@m", true));
        last_link(&link("c@m", false));
        assert!(stays_gone("c@m", 5).await);
        let back = async {
            last_link(&link("c@m", true));
        };
        assert!(!tokio::join!(stays_gone("c@m", 5), back).0, "it came back");
        last_link(&link("c@m", false));
        let again = async {
            last_link(&link("c@m", true));
            last_link(&link("c@m", false));
        };
        assert!(!tokio::join!(stays_gone("c@m", 5), again).0, "its second close has its own wait");
    }
}

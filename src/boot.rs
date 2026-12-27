//! aipro's boot (aio's `src/provider.ts`): the three cells on the app's store, served on the one
//! socket aio apps' `peer("aipro")` finds, each caller proven as itself; the engines and a door
//! a crashed aipro left behind reaped; the OpenAI-compatible address opened; and all of it let go
//! in order when aipro stops.
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use aio::prelude::*;
use aio::{Source, config::Config, http::Http, paths::AppDirs};
use aipro_contract::PEER_TYPES;
use aipro_sched::remote::DOOR;

use crate::broker::{Broker, BrokerCalls};
use crate::pool::{Pool, PoolCalls};
use crate::remote::{Remote, RemoteCalls};
use crate::{door, links};

/// The booted cells: the broker is the served app cell, the pool and the remote are served
/// beside it.
pub struct Booted {
    pub pool: Handle<Pool>,
    pub broker: Source<Broker>,
    pub remote: Handle<Remote>,
}

/// A cell on the app's store, its schedules running, closed with the app.
fn local<T: Cell>(cfg: &Config, dirs: &AppDirs) -> std::io::Result<Handle<T>> {
    let s = match &dirs.port_of {
        Some(app) => Source::<T>::open_aio(&dirs.store, app),
        None => Source::<T>::open(&dirs.store),
    };
    let Source::Local(h) = s.map_err(|e| std::io::Error::other(e.0))? else { unreachable!("a store is local") };
    h.store(|st| st.keep_history(cfg.history.keep)).map_err(|e| std::io::Error::other(e.0))?;
    Ok(h)
}

pub fn boot(cfg: &Config, dirs: &AppDirs) -> std::io::Result<Booted> {
    // A cell fires the schedules it missed while the app was off as it opens, and the effect that
    // runs one needs a current runtime (aio drops it and says so otherwise): enter aio's own.
    let _rt = aio::rt().enter();
    // What a crashed or killed aipro left running (engines, a door): it would hold GPU memory
    // and ports forever. Read before a cell opens — a schedule resumed from the store can start
    // an engine at once, and that one is this aipro's, not the reaper's.
    let stale = aipro_io::proc::stale_pid_files(&aipro_io::paths::run());
    let pool = local::<Pool>(cfg, dirs)?;
    let remote = local::<Remote>(cfg, dirs)?;
    let stopping = Arc::new(AtomicBool::new(false));
    let stop = stopping.clone();
    let http = Http::default()
        // A caller app is who it proves to be (aio's `peer()`): leases, limits and the Apps
        // tab key on that. The door speaks for apps on other machines.
        .resolve_peer(|app| {
            let role = if app == DOOR { "door" } else { "app" };
            Some(Caller { by: By::User(app.into()), role: Some(role.into()) })
        })
        // A caller app went away: its leases end with it (shutting down: every lease ends
        // anyway, and the cell takes no writes). Its queued requests end when it stays away.
        .on_link(move |p| {
            if links::last_link(p)
                && p.user != DOOR
                && !stop.load(Ordering::Relaxed)
                && let Some(b) = links::broker()
            {
                let (app, stop) = (p.user.clone(), stop.clone());
                _ = b.dropApp(app.clone());
                aio::rt().spawn(async move {
                    if links::stays_gone(&app, links::BACK_MS).await && !stop.load(Ordering::Relaxed) {
                        _ = b.dropQueued(app);
                    }
                });
            }
        })
        .door_links(true)
        .peer_types(PEER_TYPES)
        .cell(pool.clone())
        .cell(remote.clone());
    let broker = Source::<Broker>::for_app_with(cfg, dirs, http)?;
    let Source::Local(b) = &broker else { unreachable!("aipro serves its own store") };
    links::wire(&pool, b);
    let (p, r) = (pool.clone(), remote.clone());
    aio::rt().spawn(async move {
        // Engines (and a door) a crashed or killed aipro left running would hold GPU memory
        // and ports forever.
        aipro_engines::engines::reap_all(&stale).await;
        aipro_io::proc::reap_stale(&aipro_io::paths::run(), &stale, "door").await;
        if let Ok(a) = p.refresh() {
            _ = a.await;
        }
        if let Ok(a) = r.refresh() {
            _ = a.await; // reopens the door when other machines are allowed
        }
        // Programs that are not aio apps: http://127.0.0.1:7844/v1 (OpenAI's API).
        let home = aipro_io::paths::home().to_path_buf();
        match aipro_io::openai_server::up(Arc::new(links::OpenAi), home, aipro_io::openai_server::port()).await {
            Ok(h) => *OPENAI.lock().unwrap_or_else(|e| e.into_inner()) = Some(h),
            Err(e) => aio::warn!("{e}"),
        }
    });
    aio::on_stopping(move || {
        stopping.store(true, Ordering::Relaxed);
        let openai = OPENAI.lock().unwrap_or_else(|e| e.into_inner()).take();
        aio::rt().block_on(async {
            // side by side: the shell gives all of it 5 s
            let openai = async {
                if let Some(h) = openai {
                    aipro_io::openai_server::down(h).await;
                }
            };
            tokio::join!(openai, door::shut(), aipro_engines::engines::stop_all());
        });
    });
    Ok(Booted { pool, broker, remote })
}

static OPENAI: std::sync::Mutex<Option<aipro_io::openai_server::Handle>> = std::sync::Mutex::new(None);

/// `aipro --update-runtimes`: the newest engines, then exit. False: one failed.
pub fn update_runtimes() -> std::io::Result<bool> {
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    Ok(rt.block_on(aipro_engines::update::update_runtimes(&|line| println!("{line}"))))
}

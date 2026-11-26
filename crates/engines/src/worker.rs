//! What aipro's small engines share: an undo for a cancelled step, one-shot tools run through
//! `Proc` (a build, an install), a uv-made Python environment, and a Python worker's line protocol.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use aipro_io::paths::{self, Place};
use aipro_io::proc::{Proc, Spawn, failure_from_log};
use aipro_pick::models::Store;
use serde_json::Value;
use tokio::sync::oneshot;

use crate::{lock, tool};

/// Runs its closure when dropped, unless disarmed: what a cancelled (dropped) step must undo.
pub(crate) struct Undo<F: FnOnce()>(Option<F>);

impl<F: FnOnce()> Undo<F> {
    pub(crate) fn new(f: F) -> Self {
        Undo(Some(f))
    }
    pub(crate) fn disarm(mut self) {
        self.0 = None;
    }
}

impl<F: FnOnce()> Drop for Undo<F> {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

/// A store place as a model shows it.
pub(crate) fn store_of(p: &Place) -> Store {
    match p.store {
        paths::Store::Own => Store::Own,
        paths::Store::Linked => Store::Linked,
    }
}

/// Once `p` has exited: its code (polled: `Proc` has no exit wait yet).
pub(crate) async fn exit_of(p: &Proc) -> i32 {
    loop {
        if let Some(c) = p.exit_code() {
            return c;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// A one-shot tool (a clone, a build, an install) run to its end through `Proc` — niced, its whole
/// group gone with a cancelled caller. Err: `<cmd> <first arg>: ` and its last `tail` lines.
pub(crate) async fn once(
    name: &str,
    cmd: &str,
    args: &[&str],
    cwd: Option<PathBuf>,
    tail: usize,
) -> Result<(), String> {
    let p = Proc::new(name, paths::run(), None);
    p.start(cmd, args, Spawn { cwd, ..Spawn::default() }).await?;
    let code = exit_of(&p).await;
    let _ = tokio::fs::remove_file(paths::run().join(format!("{name}.pid"))).await; // it exited by itself
    if code == 0 {
        return Ok(());
    }
    tokio::time::sleep(Duration::from_millis(200)).await; // its last lines may still be on their way
    let log: Vec<String> = p.log().into_iter().filter(|l| !l.starts_with("[aipro]")).collect();
    let why = log[log.len().saturating_sub(tail)..].join(" ");
    Err(format!("{cmd} {}: {why}", args.first().unwrap_or(&"")))
}

/// `venv` made by uv (Python 3.12) with `pip` (uv pip install's arguments after `--python`). A
/// failed or cancelled install takes the half-made venv with it: it would look installed next time.
pub(crate) async fn uv_install(engine: &str, venv: &Path, pip: &[&str], no_uv: &str) -> Result<(), String> {
    if !tool("uv", &["--version"], Duration::from_secs(10)).await.is_some_and(|o| o.status.success()) {
        return Err(no_uv.into());
    }
    let py = venv.join("bin/python");
    let (venv_s, py_s) = (venv.to_string_lossy(), py.to_string_lossy());
    let name = format!("{engine}-uv");
    let mut install = ["pip", "install", "--python", &py_s].to_vec();
    install.extend(pip);
    let v = venv.to_path_buf();
    let undo = Undo::new(move || drop(tokio::spawn(async move { tokio::fs::remove_dir_all(v).await })));
    for args in [&["venv", "--python", "3.12", &venv_s][..], &install] {
        if let Err(e) = once(&name, "uv", args, None, 2).await {
            undo.disarm();
            let _ = tokio::fs::remove_dir_all(venv).await;
            return Err(e);
        }
    }
    undo.disarm();
    Ok(())
}

type Waiting = Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>;

/// A Python worker on stdin/stdout, one JSON line each way: `{"id", …}` in, `{"id", "ok", …}` out
/// (any other line is a library printing: it goes to the log).
pub(crate) struct Worker {
    pub(crate) proc: Proc,
    waiting: Waiting,
}

impl Worker {
    pub(crate) fn new(name: &str) -> Worker {
        let proc = Proc::new(name, paths::run(), None);
        let waiting: Waiting = Arc::default();
        let w = waiting.clone();
        proc.on_line(move |line, p| {
            let r: Option<Value> = serde_json::from_str(line).ok();
            match r.as_ref().and_then(|r| r["id"].as_u64()) {
                Some(id) => {
                    if let (Some(tx), Some(r)) = (lock(&w).remove(&id), r) {
                        let _ = tx.send(r); // a cancelled job's reply: nobody waits
                    }
                }
                None => p.say(line),
            }
        });
        Worker { proc, waiting }
    }

    /// One job → its reply. A worker that exits meanwhile fails the job (never a wait forever).
    pub(crate) async fn ask(&self, mut job: Value) -> Result<Value, String> {
        static N: AtomicU64 = AtomicU64::new(0);
        let id = N.fetch_add(1, Ordering::Relaxed);
        job["id"] = id.into();
        let (tx, mut rx) = oneshot::channel();
        lock(&self.waiting).insert(id, tx);
        let w = self.waiting.clone();
        let _unwait = Undo::new(move || drop(lock(&w).remove(&id)));
        // Sent to the end even when the caller is cancelled: half a line would break the next job.
        let p = self.proc.clone();
        tokio::spawn(async move { p.send(&job.to_string()).await }).await.map_err(|e| e.to_string())??;
        loop {
            tokio::select! {
                r = &mut rx => return r.map_err(|_| format!("{} stopped unexpectedly", self.proc.name())),
                _ = tokio::time::sleep(Duration::from_millis(500)) => if !self.proc.running() {
                    // its last lines may still be on their way
                    if let Ok(Ok(r)) = tokio::time::timeout(Duration::from_secs(1), &mut rx).await {
                        return Ok(r);
                    }
                    let why = failure_from_log(&self.proc.log());
                    return Err(if why.is_empty() { format!("the {} worker exited", self.proc.name()) } else { why });
                },
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undo_runs_unless_disarmed() {
        let hit = std::cell::Cell::new(0);
        drop(Undo::new(|| hit.set(hit.get() + 1)));
        Undo::new(|| hit.set(hit.get() + 10)).disarm();
        assert_eq!(hit.get(), 1);
    }
}

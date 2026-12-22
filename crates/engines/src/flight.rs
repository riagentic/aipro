//! One job many callers share (a model's load, a download, an install): spawned once per key, each
//! caller gets its progress and its result. It runs while anyone waits and is aborted when the last
//! caller is gone — a cancelled request never leaves a load or a download running for nobody.

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::{Arc, Mutex, Weak};

use tokio::sync::watch;

use crate::lock;

/// How a job reports progress.
pub(crate) type Say<P> = Arc<dyn Fn(P) + Send + Sync>;

pub(crate) struct Flights<T, P>(Mutex<BTreeMap<String, Weak<Flight<T, P>>>>);

pub(crate) struct Flight<T, P> {
    done: watch::Receiver<Option<Result<T, String>>>,
    said: watch::Receiver<Option<P>>,
    task: tokio::task::AbortHandle,
}

impl<T, P> Drop for Flight<T, P> {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl<T: Clone + Send + Sync + 'static, P: Clone + Send + Sync + 'static> Flights<T, P> {
    pub(crate) const fn new() -> Self {
        Flights(Mutex::new(BTreeMap::new()))
    }

    /// Whether `key`'s job runs (someone awaits it).
    pub(crate) fn live(&self, key: &str) -> bool {
        lock(&self.0).get(key).and_then(Weak::upgrade).is_some_and(|f| f.done.borrow().is_none())
    }

    /// `key`'s job — the running one, else `job` started now — awaited; `on` gets its progress.
    pub(crate) async fn join<F, Fut>(&self, key: &str, job: F, on: impl Fn(P)) -> Result<T, String>
    where
        F: FnOnce(Say<P>) -> Fut,
        Fut: Future<Output = Result<T, String>> + Send + 'static,
    {
        let f = {
            let mut live = lock(&self.0);
            live.retain(|_, w| w.strong_count() > 0);
            // a finished one is never joined: its result is its callers'
            match live.get(key).and_then(Weak::upgrade).filter(|f| f.done.borrow().is_none()) {
                Some(f) => f,
                None => {
                    let (done_tx, done) = watch::channel(None);
                    let (said_tx, said) = watch::channel(None);
                    let say: Say<P> = Arc::new(move |p| {
                        said_tx.send_replace(Some(p));
                    });
                    let run = job(say);
                    let task = tokio::spawn(async move {
                        done_tx.send_replace(Some(run.await));
                    })
                    .abort_handle();
                    let f = Arc::new(Flight { done, said, task });
                    live.insert(key.to_string(), Arc::downgrade(&f));
                    f
                }
            }
        };
        let (mut done, mut said) = (f.done.clone(), f.said.clone());
        loop {
            if let Some(r) = done.borrow_and_update().clone() {
                return r;
            }
            tokio::select! {
                gone = done.changed() => if gone.is_err() {
                    return done.borrow().clone().unwrap_or_else(|| Err(format!("{key}: stopped unexpectedly")));
                },
                Ok(()) = said.changed() => {
                    let p = said.borrow_and_update().clone();
                    if let Some(p) = p {
                        on(p);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::Duration;

    static F: Flights<u32, u32> = Flights::new();

    #[tokio::test]
    async fn shared_then_fresh() {
        static RUNS: AtomicU32 = AtomicU32::new(0);
        let job = |say: Say<u32>| async move {
            say(7);
            tokio::time::sleep(Duration::from_millis(50)).await;
            Ok(RUNS.fetch_add(1, Ordering::SeqCst))
        };
        let seen = Mutex::new(vec![]);
        let (a, b) = tokio::join!(F.join("k", job, |p| lock(&seen).push(p)), F.join("k", job, |_| {}));
        assert_eq!((a, b), (Ok(0), Ok(0)), "one run for both");
        assert_eq!(*lock(&seen), [7]);
        assert_eq!(F.join("k", job, |_| {}).await, Ok(1), "a finished job is never joined");
    }

    #[tokio::test]
    async fn aborted_when_the_last_caller_goes() {
        static ENDED: AtomicU32 = AtomicU32::new(0);
        struct Ends;
        impl Drop for Ends {
            fn drop(&mut self) {
                ENDED.fetch_add(1, Ordering::SeqCst);
            }
        }
        let job = |_: Say<u32>| async {
            let _e = Ends;
            tokio::time::sleep(Duration::from_secs(60)).await;
            Ok(1)
        };
        let one = tokio::time::timeout(Duration::from_millis(50), F.join("hang", job, |_| {}));
        let two = tokio::time::timeout(Duration::from_millis(100), F.join("hang", job, |_| {}));
        let (one, two) = tokio::join!(one, two);
        assert!(one.is_err() && two.is_err());
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(ENDED.load(Ordering::SeqCst), 1, "dropped once nobody waits");
        let failing = |_: Say<u32>| async { Err::<u32, _>("no".to_string()) };
        assert_eq!(F.join("hang", failing, |_| {}).await, Err("no".into()));
        let panics = |_: Say<u32>| async { panic!("boom") };
        assert_eq!(F.join("p", panics, |_| {}).await, Err("p: stopped unexpectedly".into()));
    }
}

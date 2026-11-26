//! What the cells reach outside themselves: engines and runtimes running a request, and the blob
//! store between apps. Tests register stand-in engines here, ahead of aipro's own.
use std::sync::{Arc, RwLock};

use aipro_contract::Output;
use aipro_engines::engines::Engine;
use aipro_engines::run::RunCtx;
use aipro_io::blobs::BlobStore;

static EXTRA: RwLock<Vec<&'static dyn Engine>> = RwLock::new(Vec::new());

/// A stand-in engine, found before aipro's own (tests; the engines crate keeps its list fixed).
pub fn register(e: &'static dyn Engine) {
    let mut x = EXTRA.write().unwrap_or_else(|e| e.into_inner());
    if !x.iter().any(|y| y.id() == e.id()) {
        x.push(e);
    }
}

/// The registered stand-ins.
pub fn extra() -> Vec<&'static dyn Engine> {
    EXTRA.read().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The engine `id` (a runtime id): a stand-in first, else aipro's own.
pub fn engine_for(id: &str) -> Option<&'static dyn Engine> {
    extra().into_iter().find(|e| e.id() == id).or_else(|| aipro_engines::engines::engine_for(id))
}

/// One request on its engine (an external runtime: one OpenAI-compatible call).
pub async fn run(ctx: RunCtx) -> Result<Output, String> {
    match extra().into_iter().find(|e| e.id() == ctx.model.runtime.as_str()) {
        // As `aipro_engines::run::run` wires an engine: each progress step is a piece too.
        Some(e) => {
            let (progress, chunk) = (ctx.progress.clone(), ctx.chunk.clone());
            let progress = Arc::new(move |p: aipro_engines::run::Progress| {
                chunk(aipro_contract::Chunk::Progress(p.p.clone()));
                progress(p);
            });
            e.run(RunCtx { progress, ..ctx }).await
        }
        None => aipro_engines::run::run(ctx, Arc::new(Blobs::app()?)).await,
    }
}

/// aio's blob store, as aipro's I/O reads it.
pub struct Blobs(aio::blobs::Blobs);

impl Blobs {
    pub fn app() -> Result<Self, String> {
        aio::paths::app_dirs().map(|d| Self(aio::blobs::Blobs::of(&d))).map_err(|e| e.to_string())
    }
}

impl BlobStore for Blobs {
    fn open(&self, id: &str) -> std::io::Result<Option<impl std::io::Read>> {
        match self.0.path(id)? {
            Some(p) => std::fs::File::open(p).map(Some),
            None => Ok(None),
        }
    }
    fn put(&self, bytes: impl std::io::Read, name: Option<&str>) -> std::io::Result<String> {
        self.0.put(bytes, name).map(|b| b.id)
    }
    fn list(&self) -> std::io::Result<Vec<String>> {
        Ok(self.0.list()?.into_iter().map(|b| b.id).collect())
    }
    fn delete(&self, id: &str) -> std::io::Result<bool> {
        self.0.delete(id)
    }
}

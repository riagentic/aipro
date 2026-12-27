//! The door (aio's `src/door.ts`, `src/cell/door.ts`): how apps on OTHER machines use aipro. A
//! separate aio app (`aipro-remote`), exposed to the network over TLS with one key per remote app,
//! that hands every call to the local aipro as its door. aipro's own window and local apps never
//! need a key: only this process is reachable from outside.
//!
//! A remote app: `peer("https://<host>:<port>", { token: <its key> })`, then `cell("door")`:
//! aipro's broker methods, with its `<app>@<machine>` name as `who`. Files: `POST /upload` (body =
//! the bytes) → `{ id }`, passed as `"blob:<id>"`; an output file: `GET /blob/<id>`.
use aio::http::{Http, Reply, Req, Route};
use aio::prelude::*;
use aio::serde_json::{Value, json};
use aipro_sched::remote::{DOOR, User, at_door, is_remote};

use super::io::{self, Step};

/// aipro's broker as apps on other machines see it: the same methods, each handed to the local
/// aipro. A remote app is who its key says, and calls as itself. Nothing to read: every answer is
/// a method's return.
#[aio::cell(shared, id = "door")]
pub struct Door {}

#[aio::methods]
impl Door {
    #[client]
    #[mode(parallel)]
    pub async fn capabilities(&mut self) -> aio::Result<Value> {
        io::call(json!([]), "capabilities", json!([])).await
    }

    #[client]
    #[mode(parallel)]
    pub async fn models(&mut self, task: Option<Value>) -> aio::Result<Value> {
        io::call(json!([]), "models", json!([task])).await
    }

    #[client]
    #[mode(parallel)]
    #[long]
    pub async fn ask(
        &mut self,
        cx: &Cx,
        who: String,
        need: Value,
        req: Value,
        priority: Option<Value>,
    ) -> aio::Result<Value> {
        let id: String = cx.id().to_string();
        let mut step: Step = io::relay(id.clone(), "ask", json!([who, need, req, priority])).await;
        while step.sent(cx) {
            step = io::next(id.clone()).await;
        }
        step.answer()
    }

    #[client]
    #[mode(parallel)]
    #[long]
    pub async fn connect(&mut self, cx: &Cx, who: String, need: Value, priority: Option<Value>) -> aio::Result<Value> {
        let id: String = cx.id().to_string();
        let mut step: Step = io::relay(id.clone(), "connect", json!([who, need, priority])).await;
        while step.sent(cx) {
            step = io::next(id.clone()).await;
        }
        step.answer()
    }

    #[client]
    #[mode(parallel)]
    #[long]
    pub async fn run(&mut self, cx: &Cx, lease_id: String, req: Value) -> aio::Result<Value> {
        let id: String = cx.id().to_string();
        let mut step: Step = io::relay(id.clone(), "run", json!([lease_id, req])).await;
        while step.sent(cx) {
            step = io::next(id.clone()).await;
        }
        step.answer()
    }

    #[client]
    #[mode(parallel)]
    pub async fn beat(&mut self, lease_id: String) -> aio::Result<Value> {
        io::call(json!(false), "beat", json!([lease_id])).await
    }

    #[client]
    #[mode(parallel)]
    pub async fn release(&mut self, lease_id: String) -> aio::Result<Value> {
        io::call(Value::Null, "release", json!([lease_id])).await
    }

    #[client]
    #[mode(parallel)]
    pub async fn cancel(&mut self, cx: &Cx, id: String) -> aio::Result<Value> {
        let me: String = caller(cx);
        let owner: Option<String> = io::owner(id.clone()).await;
        if !mine(&me, "cancel", owner)? {
            return Ok(json!(false));
        }
        io::call(json!(false), "cancel", json!([id])).await
    }

    /// aio's `pause` (the Rust name `pause_request`: aio-rs keeps `pause` for `Handle::pause`).
    #[client]
    #[name("pause")]
    #[mode(parallel)]
    pub async fn pause_request(&mut self, cx: &Cx, id: String, on: bool) -> aio::Result<Value> {
        let me: String = caller(cx);
        let owner: Option<String> = io::owner(id.clone()).await;
        if !mine(&me, "pause", owner)? {
            return Ok(json!(false));
        }
        io::call(json!(false), "pause", json!([id, on])).await
    }

    #[client]
    #[mode(parallel)]
    #[long]
    pub async fn download(&mut self, cx: &Cx, model: String) -> aio::Result<Value> {
        let id: String = cx.id().to_string();
        let mut step: Step = io::relay(id.clone(), "download", json!([model])).await;
        while step.sent(cx) {
            step = io::next(id.clone()).await;
        }
        step.work()
    }

    #[client]
    #[mode(parallel)]
    pub async fn loras(&mut self) -> aio::Result<Value> {
        io::call(json!([]), "loras", json!([])).await
    }

    #[client]
    #[name("addLora")]
    #[mode(parallel)]
    #[long]
    pub async fn add_lora(&mut self, cx: &Cx, source: String) -> aio::Result<Value> {
        let id: String = cx.id().to_string();
        let mut step: Step = io::relay(id.clone(), "addLora", json!([source])).await;
        while step.sent(cx) {
            step = io::next(id.clone()).await;
        }
        step.work()
    }

    #[client]
    #[name("removeLora")]
    #[mode(parallel)]
    pub async fn remove_lora(&mut self, name: String) -> aio::Result<Value> {
        io::call(json!(false), "removeLora", json!([name])).await
    }

    #[client]
    #[redact]
    #[mode(parallel)]
    pub async fn tokens(&mut self, model: String, prompt: String) -> aio::Result<Value> {
        let r: Value = io::call(Value::Null, "tokens", json!([model, prompt])).await?;
        ensure!(!r.is_null(), "{}", io::OFF);
        Ok(r)
    }
}

/// May this call run at the door? Only a remote app (by its key), as itself (aio's `atDoor`). An
/// async method's later steps are the door's own (`By::Effect`). Arguments that are no list are
/// one argument: never "no arguments".
pub fn allowed(by: &By, role: Option<&str>, method: &str, args: &Value) -> bool {
    let user = match by {
        By::Effect(_) => return true,
        By::User(id) => Some(User { id, role }),
        _ => None,
    };
    let args = match args {
        Value::Array(a) => a.as_slice(),
        one => std::slice::from_ref(one),
    };
    at_door(user, method, args)
}

/// What a route answers when aipro is not there.
fn off() -> Reply {
    Reply::json(&json!({ "error": io::OFF })).status(503)
}

/// Bytes in: straight into aipro's blob store.
async fn upload(r: Req) -> Reply {
    let Some(p) = io::aipro() else { return off() };
    let Some(body) = r.body_reader() else { return Reply::json(&json!({ "error": "empty body" })).status(400) };
    match tokio::task::spawn_blocking(move || p.blobs().put(body, None)).await {
        Ok(Ok(b)) if b.size == 0 => Reply::json(&json!({ "error": "empty body" })).status(400),
        Ok(Ok(b)) => Reply::json(&b),
        Ok(Err(e)) => Reply::json(&json!({ "error": e.to_string() })).status(400),
        Err(e) => Reply::json(&json!({ "error": e.to_string() })).status(500),
    }
}

/// Bytes out: an output file, streamed from aipro's blob store.
async fn blob(r: Req) -> Reply {
    let Some(p) = io::aipro() else { return off() };
    let id = r.param("id").unwrap_or_default();
    let file = aio::blobs::id_ok(id).then(|| p.blobs().path(id).ok().flatten()).flatten();
    match file {
        Some(f) => aio::http::serve_file(&r, f, Some("application/octet-stream")).await,
        None => Reply::json(&json!({ "error": "no such file" })).status(404),
    }
}

/// The largest upload (a recording, a picture to change).
const MAX_UPLOAD: usize = 4 << 30;

/// The door's own config: `aipro-remote`, a server on every interface (`AIPRO_DOOR_HOST` else
/// `0.0.0.0`), port `AIPRO_DOOR_PORT` else 7843, over TLS, nothing saved.
fn config() -> std::io::Result<aio::config::Config> {
    let port = std::env::var("AIPRO_DOOR_PORT").ok().and_then(|p| p.parse::<u16>().ok());
    let port = port.unwrap_or(crate::remote::DEFAULT_PORT);
    let host = std::env::var("AIPRO_DOOR_HOST").unwrap_or_else(|_| "0.0.0.0".into());
    // As an aio.toml would say it (its defaults are serde's).
    let cfg = json!({
        "app": { "id": DOOR, "name": "aipro door", "mode": "server" },
        "data": { "persist": false },
        "server": { "listen": format!("{host}:{port}"), "tls": true },
    });
    let cfg = aio::serde_json::from_value(cfg).map_err(std::io::Error::other)?;
    aio::config::Config::check(cfg).map_err(std::io::Error::other)
}

/// Run the door until it is asked to stop (aipro's `door::close`, or aipro gone).
pub fn serve(version: &str) -> std::io::Result<()> {
    let cfg = config()?;
    let dirs = aio::paths::AppDirs::at(&aipro_io::paths::home().join("door"), DOOR)?;
    aio::boot::begin(&cfg, version, &dirs)?;
    aio::before_call(|c| match allowed(c.by, c.role, c.method, c.args) {
        true => Ok(()),
        false => Err(Rejected::denied(c.method, "is for a remote app, by its key, as itself")),
    });
    let http = Http::default()
        .users(aio::auth::Users::resolve(|key| io::app_of_key(key).map(|app| (app, "app".into()))))
        // A remote app gone: its leases end, then its queued requests, as a local app's do.
        .on_link(|p| {
            if crate::links::last_link(p) && is_remote(&p.user) {
                let app = p.user.clone();
                aio::rt().spawn(async move {
                    _ = io::call(Value::Null, "dropApp", json!([app])).await;
                    if crate::links::stays_gone(&app, crate::links::BACK_MS).await {
                        _ = io::call(Value::Null, "dropQueued", json!([app])).await;
                    }
                });
            }
        })
        .route(Route::post("/upload", upload).streamed().max_body(MAX_UPLOAD))
        .route(Route::get("/blob/:id", blob));
    let _door = aio::Source::<Door>::for_server_with(&cfg, &dirs, http)?;
    aio::rt().block_on(async {
        aio::lifecycle::stop_asked()?.await;
        std::io::Result::Ok(())
    })?;
    aio::shutdown(std::time::Duration::from_secs(5));
    Ok(())
}

/// The remote app calling, read before any await: a later step's `cx.by()` is that step's
/// effect, not the caller.
fn caller(cx: &Cx) -> String {
    match cx.by() {
        By::User(me) => me.clone(),
        _ => String::new(),
    }
}

/// A remote app cancels or pauses only its own requests: false when no live request of that id is
/// in sight (as the broker answers), refused when it is another app's.
fn mine(me: &str, name: &str, owner: Option<String>) -> aio::Result<bool> {
    match owner {
        None => Ok(false),
        Some(o) if !me.is_empty() && o == me => Ok(true),
        Some(_) => Err(aio::Rejected::denied(name, "is refused: another app's request")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_keyed_remote_app_calls_as_itself() {
        let app = |id: &str| By::User(id.into());
        let ask = |who: &str| json!([who, { "task": "text" }, { "v": 1 }, null]);
        let me = app("isay@laptop");
        assert!(allowed(&me, Some("app"), "ask", &ask("isay@laptop")));
        assert!(!allowed(&me, Some("app"), "ask", &ask("gn@desk")), "as another");
        assert!(!allowed(&me, Some("app"), "ask", &json!("gn@desk")), "a lone argument is the first");
        assert!(!allowed(&me, Some("app"), "ask", &Value::Null), "no list is no `describe()`");
        assert!(allowed(&me, Some("app"), "capabilities", &json!([])));
        assert!(allowed(&me, Some("app"), "pause", &json!(["q1", true])));
        assert!(!allowed(&me, Some("app"), "dropApp", &json!(["isay@laptop"])), "aipro's, by the door alone");
        assert!(!allowed(&me, Some("app"), "forget_app", &json!(["isay@laptop"])));
        assert!(!allowed(&me, None, "capabilities", &json!([])), "no key, no call");
        assert!(!allowed(&me, Some("door"), "capabilities", &json!([])), "the door's role is aipro's to give");
        assert!(!allowed(&By::System, None, "capabilities", &json!([])));
        assert!(allowed(&By::Effect("ask".into()), None, "ask.1", &json!([])), "a call's later steps");
    }

    #[test]
    fn its_config_is_its_own_app_over_tls() {
        let cfg = config().unwrap();
        assert_eq!((cfg.app.id.as_str(), cfg.server.tls, cfg.data.persist), (DOOR, true, false));
    }
}

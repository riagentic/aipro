//! The OpenAI-compatible address: http://127.0.0.1:7844/v1 — chat completions (streamed or whole,
//! with tools and images), models, audio transcriptions and speech. Each call is an ordinary ask: it
//! queues for its turn like any app's (no deadline), and a client that hangs up cancels it. Local
//! only. The shapes are `aipro_sched::openai`'s. Plain hyper, not axum: six routes need no router,
//! and `axum::serve`'s graceful shutdown waits forever on an open stream (here: [`DRAIN`]).

use std::convert::Infallible;
use std::future::Future;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, ready};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use aipro_contract::{Chunk, Input, ModelInfo, ModelState, Need, Output, Reply, Request, Response, Task, TaskId, V1};
use aipro_media::media_catalog::KOKORO_VOICES;
use aipro_sched::openai::{
    Completion, OPENAI_PORT, OPENAI_TASKS, ask_of, completion_of, error_of, finish_of, reply_of, sse_of, tool_delta,
    usage_of, usage_sse, who_of,
};
use http_body_util::{BodyExt, Either, Full};
use hyper::body::{Body, Bytes, Frame, Incoming};
use hyper::header::{AUTHORIZATION, CACHE_CONTROL, CONTENT_TYPE, HeaderValue};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, StatusCode};
use hyper_util::rt::{TokioIo, TokioTimer};
use hyper_util::server::graceful::GracefulShutdown;
use serde::Serialize;
use serde_json::{Map, Value, json};
use tokio::sync::{mpsc, oneshot};
use tokio::task::{JoinHandle, JoinSet};

pub type BoxFuture<T> = Pin<Box<dyn Future<Output = T> + Send>>;

/// aipro's broker as the address uses it (it lives in an aio cell: injected).
pub trait Broker: Send + Sync + 'static {
    /// One ask as app `who`; `chunk` sees its progress. `Err`: the call itself failed (not a refusal).
    fn ask(
        &self,
        who: String,
        need: Need,
        req: Request,
        chunk: Box<dyn FnMut(Chunk) + Send>,
    ) -> BoxFuture<Result<Response, String>>;
    /// Request `id` leaves the queue (or stops running). Fire and forget.
    fn cancel(&self, id: String);
    /// The models that serve `task`.
    fn models(&self, task: TaskId) -> BoxFuture<Result<Vec<ModelInfo>, String>>;
}

/// The open address; [`down`] shuts it (dropping it does too, without waiting).
pub struct Handle {
    pub addr: SocketAddr,
    stop: oneshot::Sender<()>,
    task: JoinHandle<()>,
}

/// `$AIPRO_OPENAI_PORT`, else [`OPENAI_PORT`].
pub fn port() -> u16 {
    std::env::var("AIPRO_OPENAI_PORT").ok().and_then(|p| p.parse().ok()).unwrap_or(OPENAI_PORT)
}

/// How long [`down`] lets requests in flight finish: a queued stream may wait for hours. Past it they
/// are cut (their asks cancelled).
const DRAIN: Duration = Duration::from_secs(2);

/// Opens the address on 127.0.0.1:`port` (0: any free port). `home`: aipro's home (uploads pass
/// through `<home>/work`). `Err`: the port is taken (or not ours to bind), the address stays shut.
pub async fn up(broker: Arc<dyn Broker>, home: PathBuf, port: u16) -> Result<Handle, String> {
    let e = |e: std::io::Error| format!("OpenAI address: port {port} — {e}");
    let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, port)).await.map_err(e)?;
    let addr = listener.local_addr().map_err(e)?;
    let app = Arc::new(App { broker, home });
    let (stop, mut stopped) = oneshot::channel();
    let task = tokio::spawn(async move {
        let graceful = GracefulShutdown::new();
        let mut conns = JoinSet::new();
        loop {
            tokio::select! {
                _ = &mut stopped => break,
                Some(_) = conns.join_next() => {}
                a = listener.accept() => match a {
                    Ok((io, _)) => {
                        let app = app.clone();
                        let svc = service_fn(move |r| serve(app.clone(), r));
                        // the timer: hyper's 30 s limit on a request's head (a stalled client lets go)
                        let conn = http1::Builder::new().timer(TokioTimer::new()).serve_connection(TokioIo::new(io), svc);
                        conns.spawn(graceful.watch(conn));
                    }
                    // out of descriptors, say: let some close rather than spin
                    Err(_) => tokio::time::sleep(Duration::from_millis(100)).await,
                },
            }
        }
        drop(listener);
        let _ = tokio::time::timeout(DRAIN, graceful.shutdown()).await;
    }); // `conns` dropped: whatever still runs is aborted
    Ok(Handle { addr, stop, task })
}

/// Shuts the address: no new connections; those in flight get [`DRAIN`] to finish.
pub async fn down(h: Handle) {
    let _ = h.stop.send(());
    let _ = h.task.await;
}

struct App {
    broker: Arc<dyn Broker>,
    home: PathBuf,
}

type Res = hyper::Response<Either<Full<Bytes>, Sse>>;

fn reply(status: u16, mime: &str, body: impl Into<Bytes>) -> Res {
    let mut r = hyper::Response::new(Either::Left(Full::new(body.into())));
    *r.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    if let Ok(m) = HeaderValue::from_str(mime) {
        r.headers_mut().insert(CONTENT_TYPE, m);
    }
    r
}

fn json_res(status: u16, body: &impl Serialize) -> Res {
    reply(status, "application/json", serde_json::to_vec(body).unwrap_or_default())
}

fn fail(kind: &str, reason: &str) -> Res {
    let (status, body) = error_of(kind, reason);
    json_res(status, &body)
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64
}

/// A random UUID v4 (`crypto.randomUUID()`).
fn uuid() -> String {
    let mut b = [0u8; 16];
    // SAFETY: writes at most `b.len()` bytes into `b`.
    unsafe { libc::getrandom(b.as_mut_ptr().cast(), b.len(), 0) };
    b[6] = b[6] & 0x0f | 0x40;
    b[8] = b[8] & 0x3f | 0x80;
    let h: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!("{}-{}-{}-{}-{}", &h[..8], &h[8..12], &h[12..16], &h[16..20], &h[20..])
}

/// JS truthiness (absent = undefined).
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(_) => true,
    }
}

/// Cancels request `id` when dropped armed. hyper drops a hung-up client's handler future and body
/// (it watches the socket for EOF while busy), so this is the hang-up signal.
struct HangUp {
    broker: Arc<dyn Broker>,
    id: Option<String>,
}

impl HangUp {
    fn new(app: &App, id: &str) -> Self {
        HangUp { broker: app.broker.clone(), id: Some(id.into()) }
    }
    /// Answered: nothing to cancel.
    fn done(mut self) {
        self.id = None;
    }
}

impl Drop for HangUp {
    fn drop(&mut self) {
        if let Some(id) = self.id.take() {
            self.broker.cancel(id);
        }
    }
}

/// A streamed reply's body: what the ask's task writes, with the hang-up guard.
pub struct Sse {
    rx: mpsc::UnboundedReceiver<Bytes>,
    hang: Option<HangUp>,
}

impl Body for Sse {
    type Data = Bytes;
    type Error = Infallible;
    fn poll_frame(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        let b = ready!(self.rx.poll_recv(cx));
        if b.is_none()
            && let Some(h) = self.hang.take()
        {
            h.done(); // it all went out
        }
        Poll::Ready(b.map(|b| Ok(Frame::data(b))))
    }
}

/// The SSE writer. Held only by the ask's task: when it ends the stream ends, whatever the broker
/// keeps of the chunk callback (which holds it weakly).
struct Stream {
    tx: mpsc::UnboundedSender<Bytes>,
    id: String,
    model: String,
    started: AtomicBool,
    /// Tool calls went out piece by piece: the end does not send them again.
    tools_sent: AtomicBool,
    /// It stopped at its token limit.
    cut: AtomicBool,
    /// `stream_options.include_usage`: the last line says the tokens.
    wants_usage: bool,
    usage: Mutex<Option<(u64, u64)>>,
}

impl Stream {
    fn put(&self, t: String) {
        let _ = self.tx.send(t.into()); // a gone client: nobody reads
    }
    fn sse(&self, delta: Value, finish: Option<&str>) {
        self.put(sse_of(&self.id, &self.model, now_ms(), &delta, finish));
    }
    fn begin(&self) {
        if !self.started.swap(true, Ordering::Relaxed) {
            self.sse(json!({ "role": "assistant" }), None);
        }
    }
    fn chunk(&self, c: Chunk) {
        match c {
            Chunk::Delta { text } => {
                self.begin();
                self.sse(json!({ "content": text }), None);
            }
            Chunk::Reasoning { text } => {
                self.begin();
                self.sse(json!({ "reasoning_content": text }), None);
            }
            Chunk::Tool { index, id, name, arguments } => {
                self.begin();
                self.tools_sent.store(true, Ordering::Relaxed);
                self.sse(tool_delta(index, id.as_deref(), name.as_deref(), arguments.as_deref()), None);
            }
            Chunk::Usage { prompt, completion } => {
                *self.usage.lock().unwrap_or_else(|e| e.into_inner()) = Some((prompt, completion));
            }
            Chunk::Length => self.cut.store(true, Ordering::Relaxed),
            // An SSE comment: clients skip it, and the line keeps the connection alive however long
            // the queue is.
            Chunk::Progress(p) => {
                let (phase, note) = (p.phase.unwrap_or_default(), p.note.unwrap_or_default());
                if !phase.is_empty() || !note.is_empty() {
                    self.put(format!(": {phase} {note}\n\n"));
                }
            }
        }
    }
    fn end(&self, r: Result<Response, String>) {
        match r {
            Err(e) => return self.put(format!("data: {}\n\n", json!({ "error": { "message": e } }))),
            Ok(Reply::Declined(d)) => self.put(format!("data: {}\n\n", error_of(d.kind.as_str(), &d.reason).1)),
            Ok(Reply::Ok(d)) => {
                self.begin();
                let calls = match &d.output {
                    Output::Value { value } => reply_of(value).tool_calls,
                    Output::Files { .. } => Vec::new(),
                };
                if !calls.is_empty() && !self.tools_sent.load(Ordering::Relaxed) {
                    let calls: Vec<Value> = calls
                        .iter()
                        .enumerate()
                        .map(|(index, t)| json!({ "index": index, "id": t.id, "type": t.r#type, "function": t.function }))
                        .collect();
                    self.sse(json!({ "tool_calls": calls }), None);
                }
                self.sse(json!({}), Some(finish_of(self.cut.load(Ordering::Relaxed), !calls.is_empty())));
                let usage = *self.usage.lock().unwrap_or_else(|e| e.into_inner());
                if let Some((prompt, completion)) = usage.filter(|_| self.wants_usage) {
                    self.put(usage_sse(&self.id, &self.model, now_ms(), prompt, completion));
                }
            }
        }
        self.put("data: [DONE]\n\n".into());
    }
}

/// The largest body taken (it is held in memory).
const BODY_MAX_B: usize = 512 << 20;

/// `host[:port]` names this machine.
fn loopback(host: &str) -> bool {
    let name = match host.rsplit_once(':') {
        Some((h, port)) if port.bytes().all(|b| b.is_ascii_digit()) => h,
        _ => host,
    };
    ["localhost", "127.0.0.1", "[::1]"].iter().any(|l| name.eq_ignore_ascii_case(l))
}

/// A web page's doing: the browser names the page (`Origin`), or the page's own name was pointed
/// here (`Host`). A program sends neither; an app's own page (`app://…`) is no web page.
fn from_the_web(h: &hyper::HeaderMap) -> bool {
    let text = |k| h.get(k).map(|v| v.to_str().unwrap_or("?"));
    let page = text(hyper::header::ORIGIN).is_some_and(|o| {
        let host = o.strip_prefix("http://").or(o.strip_prefix("https://"));
        o == "null" || o == "?" || host.is_some_and(|h| !loopback(h))
    });
    page || text(hyper::header::HOST).is_some_and(|h| !loopback(h))
}

async fn bytes(req: hyper::Request<Incoming>) -> Option<Bytes> {
    Some(http_body_util::Limited::new(req.into_body(), BODY_MAX_B).collect().await.ok()?.to_bytes())
}

/// The body as JSON; None when it is not (or is JS-falsy, like TS `!body`).
async fn json_body(req: hyper::Request<Incoming>) -> Option<Value> {
    serde_json::from_slice(&bytes(req).await?).ok().filter(|v| truthy(Some(v)))
}

fn who(req: &hyper::Request<Incoming>) -> String {
    who_of(req.headers().get(AUTHORIZATION).and_then(|a| a.to_str().ok()))
}

async fn chat(app: &App, req: hyper::Request<Incoming>) -> Result<Res, String> {
    let who = who(&req);
    let Some(body) = json_body(req).await else { return Ok(fail("unsupported", "a JSON body")) };
    let id = uuid();
    let (need, ask) = match ask_of(&body, &id) {
        Ok(a) => a,
        Err(e) => return Ok(fail("unsupported", &e)),
    };
    let hang = HangUp::new(app, &id);
    if !truthy(body.get("stream")) {
        // progress is for streams; the tokens it took go in the answer
        let usage = Arc::new(Mutex::new(None));
        let cut = Arc::new(AtomicBool::new(false));
        let (u, l) = (usage.clone(), cut.clone());
        let chunk = move |c: Chunk| match c {
            Chunk::Usage { prompt, completion } => {
                *u.lock().unwrap_or_else(|e| e.into_inner()) = Some(usage_of(prompt, completion));
            }
            Chunk::Length => l.store(true, Ordering::Relaxed),
            _ => {}
        };
        let r = app.broker.ask(who, need, ask, Box::new(chunk)).await;
        hang.done();
        return Ok(match r? {
            Reply::Ok(d) => {
                let usage = usage.lock().unwrap_or_else(|e| e.into_inner()).take();
                json_res(200, &Completion { usage, ..completion_of(&d, now_ms(), cut.load(Ordering::Relaxed)) })
            }
            Reply::Declined(d) => fail(d.kind.as_str(), &d.reason),
        });
    }
    let (tx, rx) = mpsc::unbounded_channel();
    let model = body.get("model").and_then(Value::as_str).unwrap_or("aipro").into();
    let wants_usage = body.pointer("/stream_options/include_usage").is_some_and(|v| truthy(Some(v)));
    let s = Arc::new(Stream {
        tx,
        id,
        model,
        started: AtomicBool::new(false),
        tools_sent: AtomicBool::new(false),
        cut: AtomicBool::new(false),
        wants_usage,
        usage: Mutex::new(None),
    });
    let w = Arc::downgrade(&s);
    let chunk = move |c: Chunk| {
        if let Some(s) = w.upgrade() {
            s.chunk(c);
        }
    };
    let asked = app.broker.ask(who, need, ask, Box::new(chunk));
    tokio::spawn(async move { s.end(asked.await) });
    let mut r = hyper::Response::new(Either::Right(Sse { rx, hang: Some(hang) }));
    r.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    r.headers_mut().insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    Ok(r)
}

#[derive(Serialize)]
struct Listed<'a> {
    object: &'static str,
    data: Vec<ModelRow<'a>>,
}

#[derive(Serialize)]
struct ModelRow<'a> {
    id: &'a str,
    object: &'static str,
    owned_by: &'static str,
    /// Tokens, prompt and answer together; a task's: the model it picks now.
    #[serde(skip_serializing_if = "Option::is_none")]
    context_length: Option<u64>,
}

async fn models(app: &App) -> Res {
    let mut tasks = vec![];
    for &t in OPENAI_TASKS {
        let picked = app.broker.models(t).await.unwrap_or_default().into_iter().find(|m| m.default_for.contains(&t));
        tasks.push((t.as_str(), picked.and_then(|m| m.ctx)));
    }
    let list = app.broker.models(TaskId::TextChat).await.unwrap_or_default();
    let rows = list.iter().filter(|m| m.state != ModelState::Download).map(|m| (m.id.as_str(), m.ctx));
    let row = |(id, context_length)| ModelRow { id, object: "model", owned_by: "aipro", context_length };
    let data = tasks.into_iter().chain(rows).map(row).collect();
    json_res(200, &Listed { object: "list", data })
}

/// One multipart/form-data part.
struct Part {
    name: String,
    /// Sent with a filename: a file, not a field.
    file: bool,
    data: Bytes,
}

fn find(h: &[u8], n: &[u8]) -> Option<usize> {
    h.windows(n.len()).position(|w| w == n)
}

/// A multipart/form-data body → its parts; None: not one.
fn form(content_type: &str, body: &Bytes) -> Option<Vec<Part>> {
    let (mime, params) = content_type.split_once(';')?;
    if !mime.trim().eq_ignore_ascii_case("multipart/form-data") {
        return None;
    }
    let boundary = params.split(';').find_map(|p| p.trim().strip_prefix("boundary="))?.trim_matches('"');
    let delim = format!("\r\n--{boundary}");
    let mut at = find(body, &delim.as_bytes()[2..])? + delim.len() - 2;
    let mut parts = Vec::new();
    while !body[at..].starts_with(b"--") {
        let head_end = at + find(&body[at..], b"\r\n\r\n")?;
        let head = String::from_utf8_lossy(&body[at..head_end]);
        let start = head_end + 4;
        let end = start + find(&body[start..], delim.as_bytes())?;
        let disp = head.lines().find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.trim().eq_ignore_ascii_case("content-disposition").then_some(v)
        })?;
        let param = |key: &str| {
            disp.split(';').find_map(|p| {
                let (k, v) = p.split_once('=')?;
                (k.trim() == key).then(|| v.trim().trim_matches('"').to_string())
            })
        };
        parts.push(Part { name: param("name")?, file: param("filename").is_some(), data: body.slice(start..end) });
        at = end + delim.len();
    }
    Some(parts)
}

/// Removes the file when dropped: an upload never outlives its request, hung up or not.
struct Gone(PathBuf);

impl Drop for Gone {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[derive(Serialize)]
struct Heard<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    language: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    segments: Option<&'a Value>,
}

async fn transcribe(app: &App, req: hyper::Request<Incoming>, english: bool) -> Result<Res, String> {
    let who = who(&req);
    let ct = req.headers().get(CONTENT_TYPE).and_then(|c| c.to_str().ok()).unwrap_or("").to_string();
    let parts = match bytes(req).await {
        Some(b) => form(&ct, &b),
        None => None,
    };
    let get = |name: &str| parts.iter().flatten().find(|p| p.name == name);
    let text = |name: &str| get(name).map(|p| String::from_utf8_lossy(&p.data).into_owned()).filter(|s| !s.is_empty());
    let Some(file) = get("file").filter(|p| p.file) else {
        return Ok(fail("unsupported", "multipart with a file"));
    };
    let id = uuid();
    // aipro is on this machine: the audio goes in as a file, gone after.
    let work = app.home.join("work");
    let path = work.join(format!("openai-{id}"));
    let e = |e: std::io::Error| format!("{}: {e}", path.display());
    tokio::fs::create_dir_all(&work).await.map_err(e)?;
    let gone = Gone(path.clone());
    tokio::fs::write(&path, &file.data).await.map_err(e)?;
    let mut params = Map::new();
    if let Some(p) = text("prompt") {
        params.insert("prompt".into(), p.into());
    }
    if english {
        params.insert("translate".into(), true.into());
    }
    if let Some(t) = text("temperature") {
        // JS Number(): not a number → NaN → null in JSON
        params.insert("temperature".into(), t.trim().parse::<f64>().map_or(Value::Null, |n| json!(n)));
    }
    let input = Input { audio: Some(path.to_string_lossy().into()), lang: text("language"), ..Input::default() };
    let ask = Request { wait: None, v: V1, id: Some(id), input, params: Some(params.into_iter().collect()) };
    let need = Need { task: Some(Task::Id(TaskId::SpeechTranscribe)), ..Need::default() };
    let hang = HangUp::new(app, ask.id.as_deref().unwrap_or_default());
    let r = app.broker.ask(who, need, ask, Box::new(|_| {})).await;
    hang.done();
    drop(gone);
    let d = match r? {
        Reply::Ok(d) => d,
        Reply::Declined(d) => return Ok(fail(d.kind.as_str(), &d.reason)),
    };
    let empty = json!({});
    let v = match &d.output {
        Output::Value { value } => value,
        Output::Files { .. } => &empty,
    };
    let format = text("response_format").unwrap_or_else(|| "json".into());
    let verbose = format == "verbose_json";
    Ok(match format.as_str() {
        "text" => reply(200, "text/plain", v.get("text").and_then(Value::as_str).unwrap_or("").to_string()),
        _ => json_res(
            200,
            &Heard {
                text: v.get("text"),
                language: v.get("lang").filter(|_| verbose),
                segments: v.get("segments").filter(|_| verbose),
            },
        ),
    })
}

async fn say(app: &App, req: hyper::Request<Incoming>) -> Result<Res, String> {
    let who = who(&req);
    let b = json_body(req).await;
    let Some((b, text)) = b.as_ref().and_then(|b| Some((b, b.get("input")?.as_str()?))) else {
        return Ok(fail("unsupported", r#"{ "input": "<text>" }"#));
    };
    let id = uuid();
    let hang = HangUp::new(app, &id);
    let lang = b.get("lang").and_then(Value::as_str).unwrap_or("en").to_string(); // an aipro extra
    let voice = b.get("voice").and_then(Value::as_str).map(String::from);
    let input = Input { text: Some(text.into()), lang: Some(lang.clone()), voice, ..Input::default() };
    let params = b.get("speed").filter(|s| s.is_number()).map(|s| [("speed".to_string(), s.clone())]);
    let ask = Request { wait: None, v: V1, id: Some(id), input, params: Some(params.into_iter().flatten().collect()) };
    let need = Need { task: Some(Task::Id(TaskId::SpeechSay)), lang: Some(lang), ..Need::default() };
    let r = app.broker.ask(who, need, ask, Box::new(|_| {})).await;
    hang.done();
    let f = match r? {
        Reply::Ok(d) => match d.output {
            Output::Files { files } => files.into_iter().next(),
            Output::Value { .. } => None,
        },
        Reply::Declined(d) => return Ok(fail(d.kind.as_str(), &d.reason)),
    };
    let Some(f) = f else { return Ok(fail("failed", "no audio came back")) };
    // The bytes go back in the reply: no copy stays in ~/.aipro/outputs.
    let bytes = tokio::fs::read(&f.path).await.map_err(|e| format!("{}: {e}", f.path))?;
    let _ = tokio::fs::remove_file(&f.path).await;
    Ok(reply(200, if f.mime.is_empty() { "audio/wav" } else { &f.mime }, bytes))
}

#[derive(Serialize)]
struct Voices<'a> {
    voices: Vec<&'a str>,
    details: Vec<VoiceRow<'a>>,
}

#[derive(Serialize)]
struct VoiceRow<'a> {
    id: &'a str,
    label: &'a str,
    language: &'a str,
}

/// The voices `/v1/audio/speech` takes (Kokoro-FastAPI's shape, plus names): Kokoro's by name;
/// Czech is Piper's, picked by `lang: "cs"`.
fn voices() -> Res {
    let v = KOKORO_VOICES.iter();
    json_res(
        200,
        &Voices {
            voices: v.clone().map(|v| v.handle.as_str()).collect(),
            details: v.map(|v| VoiceRow { id: &v.handle, label: &v.label, language: &v.language }).collect(),
        },
    )
}

async fn serve(app: Arc<App>, req: hyper::Request<Incoming>) -> Result<Res, Infallible> {
    let r = match (req.method(), req.uri().path()) {
        _ if from_the_web(req.headers()) => {
            Ok(json_res(403, &json!({ "error": { "message": "not for web pages", "type": "invalid" } })))
        }
        (&Method::POST, "/v1/chat/completions") => chat(&app, req).await,
        (&Method::GET, "/v1/models") => Ok(models(&app).await),
        (&Method::POST, "/v1/audio/transcriptions") => transcribe(&app, req, false).await,
        (&Method::POST, "/v1/audio/speech") => say(&app, req).await,
        (&Method::POST, "/v1/audio/translations") => transcribe(&app, req, true).await,
        (&Method::GET, "/v1/audio/voices") => Ok(voices()),
        _ => Ok(json_res(404, &json!({ "error": { "message": "not found", "type": "invalid" } }))),
    };
    Ok(r.unwrap_or_else(|e| fail("failed", &e)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TempDir;
    use aipro_contract::Progress;
    use std::path::Path;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::sync::Notify;

    #[test]
    fn web_pages_are_told_apart() {
        let web = |k: &'static str, v: &str| {
            from_the_web(&hyper::HeaderMap::from_iter([(
                hyper::header::HeaderName::from_static(k),
                HeaderValue::from_str(v).unwrap(),
            )]))
        };
        for h in ["localhost", "127.0.0.1:7844", "LocalHost:1", "[::1]:7844", "[::1]"] {
            assert!(!web("host", h), "{h}");
        }
        for h in ["evil.example", "evil.example:7844", "127.0.0.1.evil.example", "localhost:80@evil.example"] {
            assert!(web("host", h), "{h}");
        }
        for o in ["https://evil.example", "http://127.0.0.1.evil.example:80", "null"] {
            assert!(web("origin", o), "{o}");
        }
        for o in ["http://localhost:3000", "https://127.0.0.1", "app://notes", "vscode-webview://x"] {
            assert!(!web("origin", o), "{o}");
        }
        assert!(!from_the_web(&hyper::HeaderMap::new()));
    }

    /// Answers by the last message: "tools", "think" (thinks, writes, calls a tool in two pieces,
    /// counts tokens), "refuse", "boom", "hang" (until cancelled); else
    /// streams "Hel" "lo". Speech: checks the upload / writes audio into `dir`.
    #[derive(Default)]
    struct Fake {
        dir: PathBuf,
        asked: Mutex<Vec<Request>>,
        cancelled: Mutex<Vec<String>>,
        hung: Arc<Notify>,
    }

    fn done(id: &str, output: Value) -> Response {
        serde_json::from_value(json!({ "v": 1, "ok": true, "id": id, "ms": 1, "output": output, "served": {
            "model": "llama/x", "name": "x", "engine": "llama", "task": "text.chat", "why": "asked", "note": "",
            "tier": "best", "paid": false, "loaded": true, "sizeB": 0, "params": "", "quant": "" } }))
        .unwrap()
    }

    fn refused(kind: &str, reason: &str) -> Response {
        serde_json::from_value(json!({ "v": 1, "ok": false, "kind": kind, "reason": reason })).unwrap()
    }

    impl Broker for Fake {
        fn ask(
            &self,
            _: String,
            need: Need,
            req: Request,
            mut chunk: Box<dyn FnMut(Chunk) + Send>,
        ) -> BoxFuture<Result<Response, String>> {
            self.asked.lock().unwrap().push(req.clone());
            let id = req.id.clone().unwrap();
            let (hung, dir) = (self.hung.clone(), self.dir.clone());
            Box::pin(async move {
                let value = |v| done(&id, json!({ "kind": "value", "value": v }));
                match need.task {
                    Some(Task::Id(TaskId::SpeechTranscribe)) => {
                        assert_eq!(std::fs::read(req.input.audio.unwrap()).unwrap(), b"RIFF\n--x");
                        return Ok(value(json!({ "text": "hi", "lang": "en", "segments": [] })));
                    }
                    Some(Task::Id(TaskId::SpeechSay)) => {
                        let path = dir.join("say.wav");
                        std::fs::write(&path, b"WAV").unwrap();
                        let f = json!({ "path": path, "mime": "", "blob": "" });
                        return Ok(done(&id, json!({ "kind": "files", "files": [f] })));
                    }
                    _ => {}
                }
                let last = req.input.messages.unwrap().pop().unwrap().content;
                match last.as_str() {
                    "tools" => {
                        let call =
                            json!({ "id": "c1", "type": "function", "function": { "name": "f", "arguments": "{}" } });
                        Ok(value(json!({ "text": "", "tool_calls": [call] })))
                    }
                    "think" => {
                        chunk(Chunk::Reasoning { text: "hm".into() });
                        chunk(Chunk::Delta { text: "ok".into() });
                        let piece = |id: Option<&str>, name: Option<&str>, a: &str| Chunk::Tool {
                            index: 0,
                            id: id.map(String::from),
                            name: name.map(String::from),
                            arguments: Some(a.into()),
                        };
                        chunk(piece(Some("c1"), Some("f"), "{"));
                        chunk(piece(None, None, "}"));
                        chunk(Chunk::Usage { prompt: 5, completion: 3 });
                        let call =
                            json!({ "id": "c1", "type": "function", "function": { "name": "f", "arguments": "{}" } });
                        Ok(value(json!({ "text": "ok", "tool_calls": [call] })))
                    }
                    "long" => {
                        chunk(Chunk::Delta { text: "Hel".into() });
                        chunk(Chunk::Length);
                        Ok(value(json!("Hel")))
                    }
                    "refuse" => Ok(refused("busy", "no room")),
                    "boom" => Err("broker gone".into()),
                    "hang" => {
                        chunk(Chunk::Delta { text: "a".into() });
                        hung.notified().await;
                        Ok(refused("failed", "cancelled"))
                    }
                    _ => {
                        chunk(Chunk::Progress(Progress { phase: Some("load".into()), ..Progress::default() }));
                        chunk(Chunk::Delta { text: "Hel".into() });
                        chunk(Chunk::Delta { text: "lo".into() });
                        Ok(value(json!("Hello")))
                    }
                }
            })
        }
        fn cancel(&self, id: String) {
            self.cancelled.lock().unwrap().push(id);
            self.hung.notify_one();
        }
        fn models(&self, task: TaskId) -> BoxFuture<Result<Vec<ModelInfo>, String>> {
            let m = |id: &str, state: &str, dflt: Vec<&str>, ctx: Option<u64>| {
                serde_json::from_value(json!({ "id": id, "name": id, "engine": "llama", "tasks": [], "tiers": {},
                    "defaultFor": dflt, "state": state, "sizeB": 0, "needB": 0, "params": "", "quant": "", "ctx": ctx }))
                .unwrap()
            };
            // llama/a: the code task's pick
            let code = (task == TaskId::TextCode).then_some("text.code").into_iter().collect();
            let list = vec![m("llama/a", "on disk", code, Some(262_144)), m("llama/b", "download", vec![], None)];
            Box::pin(async move { Ok(list) })
        }
    }

    async fn start(dir: &TempDir) -> (Arc<Fake>, Handle) {
        let fake = Arc::new(Fake { dir: dir.path().into(), ..Fake::default() });
        let h = up(fake.clone(), dir.path().into(), 0).await.unwrap();
        (fake, h)
    }

    fn chat_body(content: &str, stream: bool) -> String {
        json!({ "model": "m", "stream": stream, "messages": [{ "role": "user", "content": content }] }).to_string()
    }

    async fn post(h: &Handle, path: &str, body: String) -> (u16, String) {
        let r = reqwest::Client::new().post(format!("http://{}{path}", h.addr)).body(body).send().await.unwrap();
        (r.status().as_u16(), r.text().await.unwrap())
    }

    fn last_id(f: &Fake) -> String {
        f.asked.lock().unwrap().last().unwrap().id.clone().unwrap()
    }

    /// `"created":<s>` → 0: the only part of a reply that depends on the clock.
    fn unclock(s: &str) -> String {
        regex::Regex::new(r#""created":\d+"#).unwrap().replace_all(s, r#""created":0"#).into_owned()
    }

    #[tokio::test]
    async fn whole_and_errors() {
        let d = TempDir::new();
        let (fake, h) = start(&d).await;
        assert!(h.addr.ip().is_loopback());
        let (s, b) = post(&h, "/v1/chat/completions", chat_body("hi", false)).await;
        let id = last_id(&fake);
        let want = format!(
            r#"{{"id":"chatcmpl-{id}","object":"chat.completion","created":0,"model":"llama/x","choices":[{{"index":0,"message":{{"role":"assistant","content":"Hello"}},"finish_reason":"stop"}}]}}"#
        );
        assert_eq!((s, unclock(&b)), (200, want));
        let (_, b) = post(&h, "/v1/chat/completions", chat_body("tools", false)).await;
        let v: Value = serde_json::from_str(&b).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "f");
        let (_, b) = post(&h, "/v1/chat/completions", chat_body("long", false)).await;
        assert_eq!(serde_json::from_str::<Value>(&b).unwrap()["choices"][0]["finish_reason"], "length");
        let (_, b) = post(&h, "/v1/chat/completions", chat_body("long", true)).await;
        assert!(b.contains(r#""finish_reason":"length""#) && !b.contains(r#""finish_reason":"stop""#), "{b}");
        let err = |m: &str, t: &str| json!({ "error": { "message": m, "type": t } }).to_string();
        assert_eq!(post(&h, "/v1/chat/completions", chat_body("refuse", false)).await, (503, err("no room", "busy")));
        assert_eq!(
            post(&h, "/v1/chat/completions", chat_body("boom", false)).await,
            (500, err("broker gone", "failed"))
        );
        assert_eq!(post(&h, "/v1/chat/completions", "{".into()).await, (400, err("a JSON body", "unsupported")));
        let none = r#"{"messages":[]}"#.into();
        assert_eq!(
            post(&h, "/v1/chat/completions", none).await,
            (400, err("messages: a non-empty list", "unsupported"))
        );
        assert_eq!(post(&h, "/v1/nope", String::new()).await, (404, err("not found", "invalid")));
        assert!(fake.cancelled.lock().unwrap().is_empty(), "an answered call cancels nothing");

        let r = reqwest::get(format!("http://{}/v1/models", h.addr)).await.unwrap();
        let rows: Vec<(String, Option<u64>)> = r.json::<Value>().await.unwrap()["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| (m["id"].as_str().unwrap().into(), m["context_length"].as_u64()))
            .collect();
        let want = [
            ("text.chat", None),
            ("text.code", Some(262_144)),
            ("text.reason", None),
            ("vision.read", None),
            ("llama/a", Some(262_144)),
        ];
        assert_eq!(rows, want.map(|(id, c)| (id.to_string(), c)), "a task's context: its pick's");
        down(h).await;
    }

    #[tokio::test]
    async fn sse_byte_exact() {
        let d = TempDir::new();
        let (fake, h) = start(&d).await;
        let (s, b) = post(&h, "/v1/chat/completions", chat_body("hi", true)).await;
        let id = last_id(&fake);
        let sse = |delta: Value, f: Option<&str>| sse_of(&id, "m", 0, &delta, f);
        let want = [
            ": load \n\n".to_string(),
            sse(json!({ "role": "assistant" }), None),
            sse(json!({ "content": "Hel" }), None),
            sse(json!({ "content": "lo" }), None),
            sse(json!({}), Some("stop")),
            "data: [DONE]\n\n".into(),
        ];
        assert_eq!((s, unclock(&b)), (200, want.concat()));

        let (_, b) = post(&h, "/v1/chat/completions", chat_body("tools", true)).await;
        let id = last_id(&fake);
        let call =
            json!({ "index": 0, "id": "c1", "type": "function", "function": { "name": "f", "arguments": "{}" } });
        let want = [
            sse_of(&id, "m", 0, &json!({ "role": "assistant" }), None),
            sse_of(&id, "m", 0, &json!({ "tool_calls": [call] }), None),
            sse_of(&id, "m", 0, &json!({}), Some("tool_calls")),
            "data: [DONE]\n\n".into(),
        ];
        assert_eq!(unclock(&b), want.concat());

        let (_, b) = post(&h, "/v1/chat/completions", chat_body("refuse", true)).await;
        assert_eq!(b, "data: {\"error\":{\"message\":\"no room\",\"type\":\"busy\"}}\n\ndata: [DONE]\n\n");
        let (_, b) = post(&h, "/v1/chat/completions", chat_body("boom", true)).await;
        assert_eq!(b, "data: {\"error\":{\"message\":\"broker gone\"}}\n\n");
        assert!(fake.cancelled.lock().unwrap().is_empty());
        down(h).await;
    }

    #[tokio::test]
    async fn thinking_tool_pieces_and_usage_stream_as_they_come() {
        let d = TempDir::new();
        let (fake, h) = start(&d).await;
        let body = json!({ "model": "m", "stream": true, "stream_options": { "include_usage": true },
            "messages": [{ "role": "user", "content": "think" }] });
        let (_, b) = post(&h, "/v1/chat/completions", body.to_string()).await;
        let id = last_id(&fake);
        let sse = |delta: Value, f: Option<&str>| sse_of(&id, "m", 0, &delta, f);
        let want = [
            sse(json!({ "role": "assistant" }), None),
            sse(json!({ "reasoning_content": "hm" }), None),
            sse(json!({ "content": "ok" }), None),
            sse(tool_delta(0, Some("c1"), Some("f"), Some("{")), None),
            sse(tool_delta(0, None, None, Some("}")), None),
            sse(json!({}), Some("tool_calls")), // the calls went out in pieces: not again
            usage_sse(&id, "m", 0, 5, 3),
            "data: [DONE]\n\n".into(),
        ];
        assert_eq!(unclock(&b), want.concat());
        assert_eq!(
            tool_delta(0, Some("c1"), Some("f"), Some("{")),
            json!({ "tool_calls": [
            { "index": 0, "id": "c1", "type": "function", "function": { "name": "f", "arguments": "{" } }] })
        );
        // not asked for: no usage line
        let (_, b) = post(&h, "/v1/chat/completions", chat_body("think", true)).await;
        assert!(!b.contains("\"usage\""), "{b}");
        // whole: the usage in the answer
        let (_, b) = post(&h, "/v1/chat/completions", chat_body("think", false)).await;
        let v: Value = serde_json::from_str(&b).unwrap();
        assert_eq!(v["usage"], json!({ "prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8 }));
        down(h).await;
    }

    /// A client that sends `body`, reads until `seen` (or the fake was asked), then hangs up: the
    /// ask is cancelled.
    async fn hang_up(stream: bool) {
        let d = TempDir::new();
        let (fake, h) = start(&d).await;
        let body = chat_body("hang", stream);
        let mut c = tokio::net::TcpStream::connect(h.addr).await.unwrap();
        let head =
            format!("POST /v1/chat/completions HTTP/1.1\r\nhost: localhost\r\ncontent-length: {}\r\n\r\n", body.len());
        c.write_all(format!("{head}{body}").as_bytes()).await.unwrap();
        if stream {
            let mut got = Vec::new();
            while !String::from_utf8_lossy(&got).contains(r#""content":"a""#) {
                let mut b = [0u8; 1024];
                let n = c.read(&mut b).await.unwrap();
                assert!(n > 0);
                got.extend_from_slice(&b[..n]);
            }
        } else {
            while fake.asked.lock().unwrap().is_empty() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
        drop(c);
        let id = last_id(&fake);
        tokio::time::timeout(Duration::from_secs(5), async {
            while fake.cancelled.lock().unwrap().is_empty() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("cancel(id) on hang-up");
        assert_eq!(*fake.cancelled.lock().unwrap(), [id]);
        down(h).await;
    }

    #[tokio::test]
    async fn hang_up_mid_stream_cancels() {
        hang_up(true).await;
    }

    #[tokio::test]
    async fn hang_up_while_waiting_cancels() {
        hang_up(false).await;
    }

    #[tokio::test]
    async fn port_taken_is_an_error() {
        let d = TempDir::new();
        let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = taken.local_addr().unwrap().port();
        let e = up(Arc::new(Fake::default()), d.path().into(), port).await.err().unwrap();
        assert!(e.starts_with(&format!("OpenAI address: port {port} — ")), "{e}");
    }

    #[tokio::test]
    async fn audio() {
        let d = TempDir::new();
        let (fake, h) = start(&d).await;
        let body = "--x\r\ncontent-disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\ncontent-type: audio/wav\r\n\r\nRIFF\n--x\r\n--x\r\ncontent-disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n--x\r\ncontent-disposition: form-data; name=\"language\"\r\n\r\nen\r\n--x--\r\n";
        let r = reqwest::Client::new()
            .post(format!("http://{}/v1/audio/translations", h.addr))
            .header("content-type", "multipart/form-data; boundary=x")
            .body(body)
            .send()
            .await
            .unwrap();
        assert_eq!(r.text().await.unwrap(), r#"{"text":"hi","language":"en","segments":[]}"#);
        let asked = fake.asked.lock().unwrap().last().unwrap().clone();
        assert_eq!(asked.input.lang.as_deref(), Some("en"));
        assert_eq!(asked.params.unwrap().get("translate"), Some(&json!(true)));
        assert!(!Path::new(&asked.input.audio.unwrap()).exists(), "the upload is gone after");
        let err = json!({ "error": { "message": "multipart with a file", "type": "unsupported" } }).to_string();
        assert_eq!(post(&h, "/v1/audio/transcriptions", "x".into()).await, (400, err));

        let r = reqwest::Client::new()
            .post(format!("http://{}/v1/audio/speech", h.addr))
            .body(r#"{"input":"hi","voice":"af_heart","speed":1.5}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(r.headers()["content-type"], "audio/wav");
        assert_eq!(&r.bytes().await.unwrap()[..], b"WAV");
        assert!(!d.path().join("say.wav").exists(), "no copy stays");
        let asked = fake.asked.lock().unwrap().last().unwrap().clone();
        assert_eq!((asked.input.lang.as_deref(), asked.input.voice.as_deref()), (Some("en"), Some("af_heart")));
        assert_eq!(asked.params.unwrap().get("speed"), Some(&json!(1.5)));

        let v: Value = reqwest::get(format!("http://{}/v1/audio/voices", h.addr)).await.unwrap().json().await.unwrap();
        assert_eq!(v["voices"][0], "af_heart");
        assert_eq!(v["details"][0]["language"], "English (US)");
        down(h).await;
    }
}

//! A supervised child process: spawn, readable log ring, exit tracking, stop
//! with escalation (TERM → KILL). One per engine.
//!
//! Each engine leads its own process group (a launcher's server, a worker's
//! own workers go with it) and gets SIGTERM when aipro dies, even on a crash
//! (`PR_SET_PDEATHSIG`, armed from one long-lived spawner thread; the pid
//! files and `reap` are the second line).

use std::collections::{HashMap, VecDeque};
use std::os::unix::process::ExitStatusExt as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, RwLock, Weak};
use std::time::Duration;

use aipro_runners::cpu::{Cpu, EnginesCpus, cpu_list, engines_cpus};
use aipro_runners::hw::{CTX_DEFAULT, Hw, NO_HW, Reserves, place_on};
use regex::Regex;
use tokio::io::{AsyncRead, AsyncReadExt as _, AsyncWriteExt as _};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::watch;

static ANSI: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b[()][A-Z0-9]|[\x00-\x08\x0b-\x1f\x7f]").unwrap());
static SPACE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());
static FAILURE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)error|exception|traceback|failed|not found|out of memory").unwrap());
static FRAME: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"^\s*(File "|\^+$|Traceback)"#).unwrap());

/// A log line made readable: escape sequences and control bytes gone, spaces folded.
pub fn clean(t: &str) -> String {
    SPACE.replace_all(&ANSI.replace_all(t, ""), " ").trim().to_string()
}

/// The last log line that says why something broke (stack frames skipped).
pub fn failure_from_log<S: AsRef<str>>(lines: &[S]) -> String {
    lines
        .iter()
        .rev()
        .map(AsRef::as_ref)
        .find(|l| FAILURE.is_match(l) && !FRAME.is_match(l))
        .map(|l| l.chars().take(300).collect())
        .unwrap_or_default()
}

/// Log lines kept per process.
const KEEP: usize = 400;
/// `stop`'s usual grace before KILL.
pub const GRACE: Duration = Duration::from_secs(5);

type OnLine = Box<dyn FnMut(&str, &Proc) + Send>;

/// One supervised process, shared by handle (clones are the same process).
/// The last handle dropped kills a still-running engine's group.
#[derive(Clone)]
pub struct Proc(Arc<Inner>);

struct Inner {
    name: String,
    run: PathBuf,
    noise: Option<Regex>,
    log: Mutex<VecDeque<String>>,
    on_line: Mutex<Option<OnLine>>,
    state: Mutex<State>,
    starting: tokio::sync::Mutex<()>,
}

#[derive(Default)]
struct State {
    child: Option<Running>,
    exit_code: Option<i32>,
    /// The last start's exit, sent once it is fully over (log drained, pid file gone).
    exited: Option<watch::Receiver<Option<i32>>>,
}

struct Running {
    pid: u32,
    stdin: Option<Arc<tokio::sync::Mutex<ChildStdin>>>,
}

/// How to start: `runs` is what its command line holds once running, when
/// `cmd` execs another program (a launcher) — how a later aipro knows it.
#[derive(Debug, Default, Clone)]
pub struct Spawn {
    pub cwd: Option<PathBuf>,
    pub env: Vec<(String, String)>,
    pub clear_env: bool,
    pub runs: Option<String>,
    /// stderr lines go to `on_line` too (a CLI that reports on both).
    pub stderr_lines: bool,
}

/// A poisoned lock (a panicking `on_line`) must not take the engine's supervision down with it.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Proc {
    /// `run`: the pid-file folder (`paths::run()`); `noise`: log lines dropped.
    pub fn new(name: impl Into<String>, run: impl Into<PathBuf>, noise: Option<Regex>) -> Self {
        Proc(Arc::new(Inner {
            name: name.into(),
            run: run.into(),
            noise,
            log: Mutex::default(),
            on_line: Mutex::default(),
            state: Mutex::default(),
            starting: tokio::sync::Mutex::new(()),
        }))
    }

    /// A worker's stdout protocol: each stdout line goes to `f`, not to the
    /// log, and stdin opens for `send`. Set before `start`.
    pub fn on_line(&self, f: impl FnMut(&str, &Proc) + Send + 'static) {
        *lock(&self.0.on_line) = Some(Box::new(f));
    }

    pub fn name(&self) -> &str {
        &self.0.name
    }
    pub fn running(&self) -> bool {
        lock(&self.0.state).child.is_some()
    }
    /// 0: not running.
    pub fn pid(&self) -> u32 {
        lock(&self.0.state).child.as_ref().map_or(0, |c| c.pid)
    }
    /// The last exit's code (a signal `s`: 128 + s); None while running or never run.
    pub fn exit_code(&self) -> Option<i32> {
        lock(&self.0.state).exit_code
    }
    pub fn log(&self) -> Vec<String> {
        lock(&self.0.log).iter().cloned().collect()
    }
    pub fn say(&self, line: &str) {
        self.0.say(line);
    }

    /// Waits for the last start's process to end: its exit code (a signal
    /// `s`: 128 + s), with every line it printed already in the log. None:
    /// never started.
    pub async fn wait(&self) -> Option<i32> {
        let mut exited = lock(&self.0.state).exited.clone()?;
        match exited.wait_for(Option::is_some).await {
            Ok(code) => *code,
            Err(_) => self.exit_code(), // the runtime is shutting down
        }
    }

    pub async fn start<S: AsRef<str>>(&self, cmd: &str, args: &[S], opts: Spawn) -> Result<(), String> {
        let i = &self.0;
        let _one = i.starting.lock().await;
        if self.running() {
            return Ok(());
        }
        self.wait().await; // a stop still under way: never two at once
        reap(&i.run, &i.name).await;
        lock(&i.state).exit_code = None;
        let args: Vec<&str> = args.iter().map(AsRef::as_ref).collect();
        i.say(&format!("[aipro] start {}: {cmd} {}", i.name, args.join(" ")));
        let cpus = engine_cpus();
        let argv = engine_argv(cpus, cmd, &args);
        let lines = lock(&i.on_line).is_some();
        let mut c = Command::new(&argv[0]);
        c.args(&argv[1..]);
        if let Some(d) = &opts.cwd {
            c.current_dir(d);
        }
        if opts.clear_env {
            c.env_clear();
        }
        if cpus.cores > 0 {
            // thread pools (OpenMP: torch, numpy) sized to the cores engines have
            c.env("OMP_NUM_THREADS", cpus.cores.to_string());
        }
        c.envs(opts.env.iter().map(|(k, v)| (k, v)))
            .stdin(if lines { Stdio::piped() } else { Stdio::null() })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .kill_on_drop(true);
        let parent = std::process::id() as libc::pid_t;
        // SAFETY: only async-signal-safe calls (prctl, getppid) between fork and exec.
        unsafe {
            c.pre_exec(move || {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::getppid() != parent {
                    return Err(std::io::Error::from_raw_os_error(libc::ESRCH)); // aipro died meanwhile
                }
                Ok(())
            });
        }
        let mut child = spawn(c).await.map_err(|e| format!("failed to spawn {}: {e}", argv[0]))?;
        let pid = child.id().unwrap_or(0);
        let weak = Arc::downgrade(i);
        let pumps = [
            child.stdout.take().map(|o| tokio::spawn(pump(weak.clone(), o, true))),
            child.stderr.take().map(|e| tokio::spawn(pump(weak.clone(), e, opts.stderr_lines))),
        ];
        let stdin = child.stdin.take().map(|s| Arc::new(tokio::sync::Mutex::new(s)));
        let file = pid_file(&i.run, &i.name);
        // before the supervisor runs: it removes the file once the process is over
        let wrote = write_pid(&i.run, &file, pid, opts.runs.as_deref().unwrap_or(cmd)).await;
        let (tx, exited) = watch::channel(None);
        {
            let mut s = lock(&i.state);
            s.child = Some(Running { pid, stdin });
            s.exited = Some(exited);
        }
        tokio::spawn(supervise(weak, child, pumps, file.clone(), tx));
        wrote.map_err(|e| format!("{}: {e}", file.display()))
    }

    /// One line to a worker's stdin (needs `on_line`).
    pub async fn send(&self, line: &str) -> Result<(), String> {
        let stdin = lock(&self.0.state).child.as_ref().and_then(|c| c.stdin.clone());
        let stdin = stdin.ok_or_else(|| format!("{} is not running", self.0.name))?;
        let mut w = stdin.lock().await;
        let r = async {
            w.write_all(format!("{line}\n").as_bytes()).await?;
            w.flush().await
        };
        r.await.map_err(|e| format!("{}: {e}", self.0.name))
    }

    /// TERM, then KILL after `grace` — to its whole group. Resolves once it
    /// is gone; dropped before that, the escalation still runs to the end.
    pub async fn stop(&self, grace: Duration) {
        let (c, exited) = {
            let mut s = lock(&self.0.state);
            let Some(c) = s.child.take() else { return };
            (c, s.exited.clone())
        };
        let Some(exited) = exited else { return };
        let stop = async move {
            escalate(c.pid, exited, grace).await;
            drop(c.stdin); // open until then: a worker's EOF is not its stop
        };
        let _ = tokio::spawn(stop).await;
    }
}

async fn escalate(pid: u32, mut exited: watch::Receiver<Option<i32>>, grace: Duration) {
    signal_group(pid, libc::SIGTERM);
    if tokio::time::timeout(grace, exited.wait_for(Option::is_some)).await.is_err() {
        signal_group(pid, libc::SIGKILL);
        let _ = exited.wait_for(Option::is_some).await;
    }
    // the leader is gone and its group KILLed (see `supervise`): let the rest die
    for _ in 0..100 {
        // SAFETY: signal 0 only checks the group exists.
        if unsafe { libc::kill(-(pid as libc::pid_t), 0) } != 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

impl Inner {
    fn say(&self, line: &str) {
        let t = clean(line);
        if t.is_empty() || self.noise.as_ref().is_some_and(|n| n.is_match(&t)) {
            return;
        }
        let mut log = lock(&self.log);
        log.push_back(t);
        while log.len() > KEEP {
            log.pop_front();
        }
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        if let Some(c) = lock(&self.state).child.take() {
            signal_group(c.pid, libc::SIGKILL);
            let _ = std::fs::remove_file(pid_file(&self.run, &self.name));
        }
    }
}

type Job = (Command, tokio::runtime::Handle, tokio::sync::oneshot::Sender<std::io::Result<Child>>);

/// Spawns `c` from one thread that lives as long as aipro: PDEATHSIG fires
/// when the *thread* that forked ends, and callers' threads come and go
/// (tokio's blocking threads retire after 10 s idle; aio-rs runs effects on them).
async fn spawn(c: Command) -> std::io::Result<Child> {
    static SPAWNER: LazyLock<Option<std::sync::mpsc::Sender<Job>>> = LazyLock::new(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let run = move || {
            for (mut c, rt, back) in rx {
                let _rt = rt.enter(); // the child reports its exit to the caller's runtime
                let _ = back.send(c.spawn());
            }
        };
        std::thread::Builder::new().name("aipro-spawner".into()).spawn(run).ok().map(|_| tx)
    });
    let gone = || std::io::Error::other("the spawner thread is gone");
    let (back, child) = tokio::sync::oneshot::channel();
    let tx = SPAWNER.as_ref().ok_or_else(gone)?;
    tx.send((c, tokio::runtime::Handle::current(), back)).map_err(|_| gone())?;
    child.await.map_err(|_| gone())?
}

fn signal_group(pid: u32, sig: libc::c_int) {
    if pid > 1 {
        // SAFETY: plain syscall; the group is our child's (it is its leader).
        unsafe { libc::kill(-(pid as libc::pid_t), sig) };
    }
}

/// Lines out of a byte stream: `\n`, `\r` or `\r\n` end one; bytes decode
/// per line (a split UTF-8 sequence never breaks).
#[derive(Default)]
struct Lines {
    carry: Vec<u8>,
    cr: bool,
}

impl Lines {
    fn feed(&mut self, chunk: &[u8]) -> Vec<String> {
        let mut out = Vec::new();
        for &b in chunk {
            match b {
                b'\n' if self.cr => self.cr = false,
                b'\n' | b'\r' => {
                    out.push(String::from_utf8_lossy(&self.carry).into_owned());
                    self.carry.clear();
                    self.cr = b == b'\r';
                }
                _ => {
                    self.cr = false;
                    self.carry.push(b);
                }
            }
        }
        out
    }
    fn rest(self) -> Option<String> {
        (!self.carry.is_empty()).then(|| String::from_utf8_lossy(&self.carry).into_owned())
    }
}

/// `to_on_line`: its lines go to `on_line`, when set.
async fn pump(inner: Weak<Inner>, mut r: impl AsyncRead + Unpin, to_on_line: bool) {
    let mut buf = vec![0u8; 16 * 1024];
    let mut lines = Lines::default();
    while let Ok(n @ 1..) = r.read(&mut buf).await {
        let Some(i) = inner.upgrade() else { return };
        for l in lines.feed(&buf[..n]) {
            if to_on_line && let Some(f) = lock(&i.on_line).as_mut() {
                f(&l, &Proc(i.clone()));
            } else {
                i.say(&l);
            }
        }
    }
    if let (Some(rest), Some(i)) = (lines.rest(), inner.upgrade()) {
        i.say(&rest);
    }
}

/// Waits for the process, then ends what it left, drains its output into the
/// log, removes its pid file and records the exit — in that order, so a
/// `wait`er sees all of it.
async fn supervise(
    inner: Weak<Inner>,
    mut child: Child,
    pumps: [Option<tokio::task::JoinHandle<()>>; 2],
    file: PathBuf,
    tx: watch::Sender<Option<i32>>,
) {
    let pid = child.id().unwrap_or(0);
    let code = match child.wait().await {
        Ok(st) => st.code().or(st.signal().map(|s| 128 + s)).unwrap_or(-1),
        Err(_) => -1,
    };
    // Whatever it left in its group (an engine's own workers) would hold
    // memory as orphans.
    signal_group(pid, libc::SIGKILL);
    // its last lines; bounded: something that left the group may hold the pipes
    let drained = async {
        for p in pumps.into_iter().flatten() {
            let _ = p.await;
        }
    };
    let _ = tokio::time::timeout(Duration::from_secs(2), drained).await;
    // A later aipro must never reap this pid once reused — unless a new start owns the file now.
    if tokio::fs::read_to_string(&file).await.is_ok_and(|r| parse_pid_file(&r).0 == pid) {
        let _ = tokio::fs::remove_file(&file).await;
    }
    if let Some(i) = inner.upgrade() {
        {
            let mut s = lock(&i.state);
            s.exit_code = Some(code);
            if s.child.as_ref().is_some_and(|c| c.pid == pid) {
                s.child = None;
            }
        }
        i.say(&format!("[aipro] {} exited (code {code})", i.name));
    }
    let _ = tx.send(Some(code));
}

/// The argv that runs `cmd`: the desktop goes first. An engine filling every
/// core (llama.cpp in hybrid mode) froze aipro's own window. Lowest CPU
/// priority and idle disk I/O cost nothing while the machine is otherwise
/// idle. nice and ionice exec the engine, so its pid and command line stay
/// its own. And never on the reserved cores (`aipro_runners::cpu`): the OS
/// and other apps keep whole cores however hard the engine works. taskset
/// execs too.
pub fn engine_argv(cpus: &EnginesCpus, cmd: &str, args: &[&str]) -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    if !cpus.cpus.is_empty() {
        v.extend(["taskset".into(), "-c".into(), cpu_list(&cpus.cpus)]);
    }
    v.extend(["nice", "-n", "19", "ionice", "-c", "3", cmd].map(String::from));
    v.extend(args.iter().map(|a| a.to_string()));
    v
}

/// This machine's logical CPUs and their cores (Linux sysfs; empty
/// elsewhere — then engines are not pinned).
fn cpu_layout() -> Vec<Cpu> {
    let at = Path::new("/sys/devices/system/cpu");
    let read = |cpu: &str, f: &str| std::fs::read_to_string(at.join(cpu).join("topology").join(f));
    let Ok(rd) = std::fs::read_dir(at) else { return Vec::new() };
    rd.flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let n = name.strip_prefix("cpu").filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))?;
            // offline CPU: no topology
            let (pkg, core) = (read(&name, "physical_package_id").ok()?, read(&name, "core_id").ok()?);
            Some(Cpu { cpu: n.parse().ok()?, core: format!("{}:{}", pkg.trim(), core.trim()) })
        })
        .collect()
}

/// The CPUs engines run on, and how many whole cores that is.
pub fn engine_cpus() -> &'static EnginesCpus {
    static CPUS: LazyLock<EnginesCpus> = LazyLock::new(|| engines_cpus(&cpu_layout()));
    &CPUS
}

// An engine outlives a crashed or killed aipro. Each start records
// `<pid> <cmd>`; the next aipro ends that process — only when the pid still
// runs that exact command (a reused pid is someone else's), never by name.
// The TypeScript aipro writes and reads the same files.
fn pid_file(run: &Path, name: &str) -> PathBuf {
    run.join(format!("{name}.pid"))
}

async fn write_pid(run: &Path, file: &Path, pid: u32, cmd: &str) -> std::io::Result<()> {
    tokio::fs::create_dir_all(run).await?;
    tokio::fs::write(file, format!("{pid} {cmd}")).await
}

/// `<pid> <cmd>` → (pid, cmd); a bad pid is 0.
pub fn parse_pid_file(rec: &str) -> (u32, &str) {
    let (pid, cmd) = rec.split_once(' ').unwrap_or((rec, ""));
    (pid.parse().unwrap_or(0), cmd)
}

/// Whether `pid`'s command line (`/proc/<pid>/cmdline`, NULs as spaces)
/// still runs `cmd`: a whole argument or its file name ("uv" is not `uvicorn`).
pub fn is_ours(pid: u32, cmd: &str, cmdline: &str) -> bool {
    let line = format!(" {cmdline} ");
    pid > 1 && !cmd.is_empty() && [' ', '/'].iter().any(|c| line.contains(&format!("{c}{cmd} ")))
}

/// `/proc/<pid>/cmdline`, NULs as spaces ("" when gone or a zombie).
pub(crate) fn cmdline(pid: u32) -> String {
    std::fs::read(format!("/proc/{pid}/cmdline"))
        .map(|b| String::from_utf8_lossy(&b).replace('\0', " "))
        .unwrap_or_default()
}

/// End a previous aipro's engine `name`, if it still runs that command.
/// One that leads its own group (a Rust aipro's) goes with its group.
pub async fn reap(run: &Path, name: &str) -> bool {
    let file = pid_file(run, name);
    let rec = tokio::fs::read_to_string(&file).await.unwrap_or_default();
    if rec.is_empty() {
        return false;
    }
    reap_record(&file, &rec).await
}

/// End the engine `file` names (`rec`: `<pid> <cmd>`), if it still runs that command.
async fn reap_record(file: &Path, rec: &str) -> bool {
    let (pid, cmd) = parse_pid_file(rec);
    let ours = is_ours(pid, cmd, &cmdline(pid));
    if ours {
        let p = pid as libc::pid_t;
        // SAFETY: plain syscalls on a process verified above to run `cmd`.
        let target = if unsafe { libc::getpgid(p) } == p { -p } else { p };
        let gone = || !is_ours(pid, cmd, &cmdline(pid));
        unsafe { libc::kill(target, libc::SIGTERM) };
        for _ in 0..50 {
            if gone() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        if !gone() {
            unsafe { libc::kill(target, libc::SIGKILL) };
        }
    }
    let _ = tokio::fs::remove_file(file).await;
    ours
}

/// The pid files `run` holds right now, `(name, record)`. A boot takes this before opening
/// anything that may start an engine: what a crashed aipro left is reaped, its own is not.
pub fn stale_pid_files(run: &Path) -> Vec<(String, String)> {
    let Ok(rd) = std::fs::read_dir(run) else { return Vec::new() };
    rd.flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?.strip_suffix(".pid")?.to_string();
            let rec = std::fs::read_to_string(e.path()).ok()?;
            (!rec.is_empty()).then_some((name, rec))
        })
        .collect()
}

/// End the engines `stale` (`stale_pid_files`) names that are `prefix` or `prefix-…`, side by
/// side: those a previous aipro left, as they were then.
pub async fn reap_stale(run: &Path, stale: &[(String, String)], prefix: &str) {
    let mine: Vec<(PathBuf, String)> = stale
        .iter()
        .filter(|(n, _)| n == prefix || n.starts_with(&format!("{prefix}-")))
        .map(|(n, rec)| (pid_file(run, n), rec.clone()))
        .collect();
    let mut set = tokio::task::JoinSet::new();
    for (file, rec) in mine {
        set.spawn(async move { reap_record(&file, &rec).await });
    }
    set.join_all().await;
}

/// Reap every engine process whose name is `prefix` or starts with `prefix-`, as `run` holds
/// them now.
pub async fn reap_as(run: &Path, prefix: &str) {
    reap_stale(run, &stale_pid_files(run), prefix).await;
}

/// A free loopback port (the preferred one when it is free).
pub fn free_port(preferred: u16) -> u16 {
    [preferred, 0]
        .into_iter()
        .find_map(|p| std::net::TcpListener::bind(("127.0.0.1", p)).and_then(|l| l.local_addr()).ok())
        .map_or(preferred, |a| a.port())
}

/// The live VRAM policy, set by the pool on every probe.
pub struct Policy {
    pub hw: Hw,
    pub reserves: Reserves,
    /// The most context a model is loaded with.
    pub ctx: u64,
}

pub static POLICY: RwLock<Policy> = RwLock::new(Policy { hw: NO_HW, reserves: Reserves::new(), ctx: CTX_DEFAULT });

/// CUDA index of the NVIDIA GPU aipro would take first: one without a monitor
/// when it has room, else the roomiest ("" = none has room: let the engine fall
/// back to CPU offload).
pub fn place_gpu() -> String {
    let p = POLICY.read().unwrap_or_else(|e| e.into_inner());
    gpu_for(&p.hw, &p.reserves)
}

/// `place_gpu` over a given policy. Pure.
pub fn gpu_for(hw: &Hw, reserves: &Reserves) -> String {
    let nv = Hw { gpus: hw.gpus.iter().filter(|g| g.id.starts_with("nvidia:")).cloned().collect(), ..hw.clone() };
    // need 0: any card with room; the display GPU only when no other has any
    place_on(&nv, reserves, 0, false)
        .and_then(|on| on.first().map(|g| g.id["nvidia:".len()..].to_string()))
        .unwrap_or_default()
}

/// Total bytes under a directory (cached: weights don't change under us).
/// Links are not followed.
pub async fn dir_size(dir: &Path) -> u64 {
    static SIZES: LazyLock<Mutex<HashMap<PathBuf, u64>>> = LazyLock::new(Mutex::default);
    if let Some(&n) = lock(&SIZES).get(dir) {
        return n;
    }
    fn walk(d: &Path) -> u64 {
        let Ok(rd) = std::fs::read_dir(d) else { return 0 };
        rd.flatten()
            .map(|e| match e.file_type() {
                Ok(t) if t.is_dir() => walk(&e.path()),
                Ok(t) if t.is_file() => e.metadata().map_or(0, |m| m.len()),
                _ => 0,
            })
            .sum()
    }
    let d = dir.to_path_buf();
    let n = tokio::task::spawn_blocking(move || walk(&d)).await.unwrap_or(0);
    lock(&SIZES).insert(dir.to_path_buf(), n);
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TempDir;
    use aipro_runners::hw::Gpu;
    use std::time::Instant;

    #[test]
    fn clean_strips_ansi_and_controls() {
        assert_eq!(clean("\x1b[1;32mok\x1b[0m  done\t\x07!"), "ok done !");
        assert_eq!(clean("\x1b(Bplain\x1b[?25l"), "plain");
        assert_eq!(clean("  \r\n "), "");
    }

    #[test]
    fn failure_skips_frames() {
        let log = [
            "loading",
            "RuntimeError: CUDA out of memory",
            "Traceback (most recent call last):",
            r#"  File "x.py", line 3, in <module>"#,
            "   ^^^^^",
            "done",
        ];
        assert_eq!(failure_from_log(&log), "RuntimeError: CUDA out of memory");
        assert_eq!(failure_from_log(&["all good"]), "");
        assert_eq!(failure_from_log(&["error ".repeat(100)]).chars().count(), 300);
    }

    #[test]
    fn lines_split_across_chunks() {
        let mut l = Lines::default();
        assert_eq!(l.feed(b"a\r"), ["a"]);
        assert_eq!(l.feed(b"\nb\rc\n\xc5"), ["b", "c"]);
        assert_eq!(l.feed(b"\xa1\n\ntail"), ["š", ""]);
        assert_eq!(l.rest().as_deref(), Some("tail"));
    }

    #[test]
    fn pid_file_format() {
        assert_eq!(parse_pid_file("123 /opt/llama-server -m x"), (123, "/opt/llama-server -m x"));
        assert_eq!(parse_pid_file("123"), (123, ""));
        assert_eq!(parse_pid_file("x y"), (0, "y"));
        let line = "/opt/llama-server -m x \0".replace('\0', " ");
        assert!(is_ours(123, "/opt/llama-server", &line));
        assert!(!is_ours(123, "/opt/other", &line));
        assert!(!is_ours(123, "", &line));
        assert!(is_ours(123, "uv", "/x/bin/uv pip install") && is_ours(123, "uv", "nice -n 19 uv venv"));
        assert!(!is_ours(123, "uv", "python /x/uvicorn app"), "a reused pid");
        assert!(!is_ours(123, "git", "node /home/x/github/a.js"), "a reused pid");
        assert!(!is_ours(1, "/opt/llama-server", &line));
    }

    #[test]
    fn argv_pins_and_yields() {
        let cpus = EnginesCpus { cpus: vec![4, 5, 6, 8], cores: 3 };
        assert_eq!(
            engine_argv(&cpus, "srv", &["-p", "1"]),
            ["taskset", "-c", "4-6,8", "nice", "-n", "19", "ionice", "-c", "3", "srv", "-p", "1"]
        );
        let none = EnginesCpus { cpus: vec![], cores: 0 };
        assert_eq!(engine_argv(&none, "srv", &[]), ["nice", "-n", "19", "ionice", "-c", "3", "srv"]);
    }

    #[test]
    fn gpu_for_picks_nvidia_roomiest_without_a_monitor() {
        let g = |id: &str, total: u64, used: u64, display: bool| Gpu {
            id: id.into(),
            name: String::new(),
            total_b: total,
            used_b: used,
            util: 0.0,
            display,
            procs: None,
        };
        let hw = Hw {
            gpus: vec![g("amd:card0", 100, 0, false), g("nvidia:0", 10, 5, false), g("nvidia:1", 20, 5, false)],
            ..NO_HW
        };
        assert_eq!(gpu_for(&hw, &Reserves::new()), "1");
        // the display GPU is roomier, but the one without a monitor goes first
        let gb = |n: u64| n << 30;
        let hw = Hw { gpus: vec![g("nvidia:0", gb(32), 0, true), g("nvidia:1", gb(24), gb(10), false)], ..NO_HW };
        assert_eq!(gpu_for(&hw, &Reserves::new()), "1");
        // only the display GPU has room: it is used
        let hw = Hw { gpus: vec![g("nvidia:0", gb(32), 0, true), g("nvidia:1", gb(4), gb(4), false)], ..NO_HW };
        assert_eq!(gpu_for(&hw, &Reserves::new()), "0");
        assert_eq!(gpu_for(&NO_HW, &Reserves::new()), "");
    }

    #[test]
    fn free_port_prefers() {
        let l = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let taken = l.local_addr().unwrap().port();
        let p = free_port(taken);
        assert_ne!(p, taken);
        assert_ne!(p, 0);
    }

    fn alive(pid: u32) -> bool {
        !cmdline(pid).is_empty()
    }

    async fn until(mut f: impl FnMut() -> bool) -> bool {
        for _ in 0..200 {
            if f() {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        false
    }

    #[tokio::test]
    async fn runs_logs_and_exits() {
        let d = TempDir::new();
        let p = Proc::new("t-exit", d.path(), Some(Regex::new("^noise").unwrap()));
        p.start("sh", &["-c", "echo out; echo noise >&2; echo '\x1b[31merr\x1b[0m' >&2; exit 3"], Spawn::default())
            .await
            .unwrap();
        let rec = std::fs::read_to_string(d.path().join("t-exit.pid")).unwrap();
        let (pid, cmd) = parse_pid_file(&rec);
        assert!(pid > 1 && cmd == "sh", "{rec}");
        assert_eq!(p.wait().await, Some(3)); // no polling: the log is complete
        assert_eq!(p.exit_code(), Some(3));
        assert!(!p.running());
        assert!(!d.path().join("t-exit.pid").exists(), "pid file outlived its process");
        let log = p.log();
        assert!(log[0].starts_with("[aipro] start t-exit: sh -c"));
        for l in ["out", "err", "[aipro] t-exit exited (code 3)"] {
            assert!(log.iter().any(|x| x == l), "{l} in {log:?}");
        }
        assert!(!log.iter().any(|x| x.starts_with("noise")));
        assert_eq!(p.send("x").await, Err("t-exit is not running".into()));
    }

    #[tokio::test]
    async fn wait_sees_every_line() {
        let d = TempDir::new();
        let p = Proc::new("t-wait", d.path(), None);
        assert_eq!(p.wait().await, None); // never started
        p.start(
            "sh",
            &["-c", "i=0; while [ $i -lt 2000 ]; do echo l$i; i=$((i+1)); done; printf tail; exit 7"],
            Spawn::default(),
        )
        .await
        .unwrap();
        assert_eq!(p.wait().await, Some(7));
        let log = p.log();
        let n = log.len();
        assert_eq!(log[n - 3..], ["l1999", "tail", "[aipro] t-wait exited (code 7)"]);
        assert_eq!(p.wait().await, Some(7)); // again: the same exit
    }

    #[tokio::test]
    async fn pid_file_kept_when_no_longer_ours() {
        let d = TempDir::new();
        let p = Proc::new("t-handover", d.path(), None);
        p.start("sh", &["-c", "read x"], Spawn { runs: Some("read x".into()), ..Spawn::default() }).await.unwrap();
        let file = d.path().join("t-handover.pid");
        std::fs::write(&file, "999999999 a newer start").unwrap();
        p.stop(GRACE).await;
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "999999999 a newer start");
    }

    #[tokio::test]
    async fn stop_finishes_when_its_caller_gives_up() {
        let d = TempDir::new();
        let p = Proc::new("t-abandon", d.path(), None);
        p.start("sh", &["-c", "trap '' TERM; echo ready; while :; do sleep 1; done"], Spawn::default()).await.unwrap();
        assert!(until(|| p.log().iter().any(|l| l == "ready")).await);
        let pid = p.pid();
        // TERM sent, then the caller is dropped mid-grace
        assert!(tokio::time::timeout(Duration::from_millis(50), p.stop(Duration::from_millis(300))).await.is_err());
        assert_eq!(tokio::time::timeout(Duration::from_secs(5), p.wait()).await, Ok(Some(137)));
        assert!(!alive(pid));
        assert!(!d.path().join("t-abandon.pid").exists());
    }

    #[tokio::test]
    async fn worker_line_protocol() {
        let d = TempDir::new();
        let p = Proc::new("t-worker", d.path(), None);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        p.on_line(move |l, proc| {
            if l.starts_with("got ") {
                let _ = tx.send(l.to_string());
            } else {
                proc.say(l);
            }
        });
        let env = vec![("AIPRO_T".into(), "v".into())];
        let script = r#"echo "env $AIPRO_T $OMP_NUM_THREADS"; while read l; do echo "got $l"; done"#;
        p.start("sh", &["-c", script], Spawn { env, runs: Some("while read".into()), ..Spawn::default() })
            .await
            .unwrap();
        p.send("a").await.unwrap();
        p.send("b c").await.unwrap();
        assert_eq!(rx.recv().await.as_deref(), Some("got a"));
        assert_eq!(rx.recv().await.as_deref(), Some("got b c"));
        assert!(p.log().iter().any(|l| l.starts_with("env v")));
        let pid = p.pid();
        assert_eq!(std::fs::read_to_string(d.path().join("t-worker.pid")).unwrap(), format!("{pid} while read"));
        p.stop(GRACE).await;
        assert!(!p.running());
        assert_eq!(p.exit_code(), Some(143));
        assert!(!d.path().join("t-worker.pid").exists());
    }

    #[tokio::test]
    async fn stderr_lines_go_to_on_line_too() {
        let d = TempDir::new();
        let p = Proc::new("t-stderr", d.path(), None);
        let got = Arc::new(Mutex::new(vec![]));
        let g = got.clone();
        p.on_line(move |l, _| lock(&g).push(l.to_string()));
        p.start("sh", &["-c", "echo out; echo err >&2"], Spawn { stderr_lines: true, ..Spawn::default() })
            .await
            .unwrap();
        assert_eq!(p.wait().await, Some(0));
        let mut got = lock(&got).clone();
        got.sort();
        assert_eq!(got, ["err", "out"]);
        assert!(!p.log().iter().any(|l| l == "out" || l == "err"));
    }

    #[tokio::test]
    async fn stop_escalates_to_kill() {
        let d = TempDir::new();
        let p = Proc::new("t-stubborn", d.path(), None);
        p.start("sh", &["-c", "trap '' TERM; echo ready; while :; do sleep 1; done"], Spawn::default()).await.unwrap();
        assert!(until(|| p.log().iter().any(|l| l == "ready")).await);
        let t = Instant::now();
        p.stop(Duration::from_millis(300)).await;
        assert!(t.elapsed() >= Duration::from_millis(300));
        assert_eq!(p.exit_code(), Some(137));
    }

    #[tokio::test]
    async fn stop_reaches_grandchild() {
        let d = TempDir::new();
        let p = Proc::new("t-group", d.path(), None);
        p.start("sh", &["-c", "sleep 300 & echo kid $!; wait"], Spawn::default()).await.unwrap();
        let mut kid = 0;
        assert!(
            until(|| {
                kid = p.log().iter().find_map(|l| l.strip_prefix("kid ")?.parse().ok()).unwrap_or(0);
                kid > 0
            })
            .await
        );
        // `$!` is said once forked, maybe before the kid execs `sleep`.
        assert!(until(|| cmdline(kid).starts_with("sleep 300")).await, "kid {kid} never ran sleep");
        p.stop(GRACE).await;
        assert!(until(|| !alive(kid)).await, "grandchild {kid} outlived stop");
    }

    #[tokio::test]
    async fn drop_kills_group() {
        let d = TempDir::new();
        let p = Proc::new("t-drop", d.path(), None);
        p.start("sleep", &["300"], Spawn::default()).await.unwrap();
        let pid = p.pid();
        drop(p);
        assert!(until(|| !alive(pid)).await);
        assert!(!d.path().join("t-drop.pid").exists());
    }

    #[tokio::test]
    async fn reaps_only_what_still_runs_its_cmd() {
        let d = TempDir::new();
        let run = d.path();
        // A previous aipro's engine (not a group leader, as the TS aipro's are).
        let mut eng = std::process::Command::new("sleep").arg("301").spawn().unwrap();
        let pid = eng.id();
        let reaper = std::thread::spawn(move || eng.wait().unwrap());
        // Foreign: the pid runs something else now.
        std::fs::write(run.join("llama-x.pid"), format!("{pid} /opt/not-it")).unwrap();
        assert!(!reap(run, "llama-x").await);
        assert!(alive(pid));
        assert!(!run.join("llama-x.pid").exists());
        // Ours: ended, file gone.
        std::fs::write(run.join("llama-y.pid"), format!("{pid} sleep 301")).unwrap();
        std::fs::write(run.join("llama.pid"), "999999999 sleep").unwrap(); // stale: no such pid
        std::fs::write(run.join("llamas-z.pid"), format!("{pid} sleep 301")).unwrap(); // another engine
        reap_as(run, "llama").await;
        assert!(reaper.join().unwrap().signal() == Some(libc::SIGTERM));
        assert!(!run.join("llama-y.pid").exists());
        assert!(!run.join("llama.pid").exists());
        assert!(run.join("llamas-z.pid").exists());
        assert!(!reap(run, "nothing").await);
    }

    #[tokio::test]
    async fn reaps_what_was_there_when_boot_looked_not_what_came_after() {
        let d = TempDir::new();
        let run = d.path();
        // What the crashed aipro left: nothing worth a process (a pid that is gone).
        std::fs::write(run.join("llama-old.pid"), "999999999 sleep 303").unwrap();
        let stale = stale_pid_files(run);
        // This aipro's own engine, started after boot looked: it must live.
        let mut mine = std::process::Command::new("sleep").arg("304").spawn().unwrap();
        let pid = mine.id();
        std::fs::write(run.join("llama-new.pid"), format!("{pid} sleep 304")).unwrap();
        std::fs::write(run.join("door.pid"), format!("{pid} sleep 304")).unwrap();
        reap_stale(run, &stale, "llama").await;
        assert!(alive(pid), "reaped an engine started after boot");
        assert!(run.join("llama-new.pid").exists());
        assert!(!run.join("llama-old.pid").exists(), "the stale one is gone");
        assert!(mine.kill().is_ok());
        _ = mine.wait();
    }

    #[tokio::test]
    async fn start_reaps_its_previous_self() {
        let d = TempDir::new();
        let mut old = std::process::Command::new("sleep").arg("302").spawn().unwrap();
        let pid = old.id();
        let reaper = std::thread::spawn(move || old.wait().unwrap());
        std::fs::write(d.path().join("t-again.pid"), format!("{pid} sleep 302")).unwrap();
        let p = Proc::new("t-again", d.path(), None);
        p.start("true", &[] as &[&str], Spawn::default()).await.unwrap();
        assert!(reaper.join().unwrap().signal() == Some(libc::SIGTERM));
        p.stop(GRACE).await;
    }

    #[test]
    fn engine_outlives_the_thread_that_started_it() {
        let d = TempDir::new();
        let rt = tokio::runtime::Builder::new_current_thread()
            .thread_keep_alive(Duration::from_millis(1))
            .enable_all()
            .build()
            .unwrap();
        let p = Proc::new("t-blocking", d.path(), None);
        let (h, q) = (rt.handle().clone(), p.clone());
        let tid = rt
            .block_on(rt.spawn_blocking(move || {
                h.block_on(q.start("sleep", &["304"], Spawn::default())).unwrap();
                // SAFETY: plain syscall.
                unsafe { libc::gettid() }
            }))
            .unwrap();
        let pid = p.pid();
        let task = format!("/proc/self/task/{tid}");
        rt.block_on(async {
            assert!(until(|| !Path::new(&task).exists()).await, "blocking thread {tid} never retired");
            tokio::time::sleep(Duration::from_millis(200)).await; // a SIGTERM would have landed
            let ok = cmdline(pid).starts_with("sleep 304") && p.running();
            p.stop(GRACE).await;
            assert!(ok, "engine {pid} died with the thread that started it");
        });
    }

    const PDEATH_RUN: &str = "AIPRO_IO_TEST_PDEATH_RUN";

    /// Plays a crashing aipro for `engine_dies_with_aipro` (run by it only).
    #[tokio::test]
    #[ignore]
    async fn pdeath_helper() {
        let Some(run) = std::env::var_os(PDEATH_RUN) else { return };
        let p = Proc::new("t-orphan", PathBuf::from(run), None);
        p.start("sleep", &["303"], Spawn::default()).await.unwrap();
        println!("ENGINE {}", p.pid());
        tokio::time::sleep(Duration::from_secs(300)).await;
    }

    #[tokio::test]
    async fn engine_dies_with_aipro() {
        use std::io::BufRead as _;
        let d = TempDir::new();
        let mut aipro = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "proc::tests::pdeath_helper", "--ignored", "--nocapture"])
            .env(PDEATH_RUN, d.path())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let out = std::io::BufReader::new(aipro.stdout.take().unwrap());
        let engine: u32 =
            out.lines().map_while(Result::ok).find_map(|l| l.strip_prefix("ENGINE ")?.parse().ok()).unwrap();
        let execd = until(|| cmdline(engine).starts_with("sleep 303")).await; // taskset → nice → ionice → sleep
        aipro.kill().unwrap(); // SIGKILL: no destructor runs
        aipro.wait().unwrap();
        assert!(execd, "{}", cmdline(engine));
        assert!(until(|| !alive(engine)).await, "engine {engine} outlived its aipro");
    }
}

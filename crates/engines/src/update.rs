//! `aipro --update-runtimes`: the newest llama.cpp, Basalt and Strata releases, without rebuilding
//! aipro. Each version unpacks into its own folder under `engines/` and is taken only once it
//! starts; until then, and when anything fails, the one before stays in use.

use std::path::{Path, PathBuf};
use std::time::Duration;

use aipro_io::paths;
use serde_json::Value;

use crate::download::{download, sha256_file, untar};
use crate::{NET, exists, llama, tool};

/// How long a package install may take.
const SETUP: Duration = Duration::from_secs(30 * 60);
const BASALT: &str = "jesdga95/basalt";
const STRATA: &str = "Niko1221/Strata";

/// Where a runtime's versions live, `current` linking to the one in use.
pub(crate) fn root_of(name: &str) -> PathBuf {
    paths::home().join("engines").join(name)
}

/// The version of `name` this command installed last, as its real folder.
pub(crate) fn current(name: &str) -> Option<PathBuf> {
    std::fs::canonicalize(root_of(name).join("current")).ok()
}

/// Update every runtime that runs on this machine, saying what happens. False: one failed.
pub async fn update_runtimes(say: &(dyn Fn(&str) + Send + Sync)) -> bool {
    let mut ok = true;
    let mut tell = |name: &str, r: Result<String, String>| match r {
        Ok(done) => say(&format!("{name}: {done}")),
        Err(why) => {
            ok = false;
            say(&format!("{name}: kept as it was — {why}"));
        }
    };
    tell("llama.cpp", llama::update(say).await);
    if exists("/proc/driver/nvidia").await {
        tell("basalt", basalt(say).await);
        tell("strata", strata(say).await);
    } else {
        say("basalt, strata: skipped, they need an NVIDIA GPU");
    }
    ok
}

async fn latest(repo: &str) -> Result<Value, String> {
    let url = format!("https://api.github.com/repos/{repo}/releases/latest");
    let res = NET.get(&url).timeout(Duration::from_secs(20)).send().await.map_err(|e| e.to_string())?;
    let res = res.error_for_status().map_err(|e| e.to_string())?;
    res.json().await.map_err(|e| e.to_string())
}

/// A release's tag, safe as a folder name.
fn tag_of(release: &Value) -> Result<&str, String> {
    let tag = release["tag_name"].as_str().unwrap_or("");
    let plain = tag.starts_with('v') && tag.chars().all(|c| c.is_ascii_alphanumeric() || c == '.');
    plain.then_some(tag).ok_or_else(|| format!("unexpected release tag {tag:?}"))
}

async fn run(dir: &Path, cmd: &str, args: &[&str]) -> Result<(), String> {
    let dir = dir.to_string_lossy().into_owned();
    // `env -C`: the tool helper takes no folder
    let all: Vec<&str> = ["-C", &dir, cmd].into_iter().chain(args.iter().copied()).collect();
    let out = tool("env", &all, SETUP).await.ok_or_else(|| format!("{cmd} did not finish"))?;
    if out.status.success() {
        return Ok(());
    }
    let err = String::from_utf8_lossy(&out.stderr);
    let tail: Vec<&str> = err.lines().rev().take(3).collect();
    Err(format!("{cmd} failed: {}", tail.into_iter().rev().collect::<Vec<_>>().join(" · ")))
}

/// The release archive at `url` as `engines/<name>/<tag>`: fetched, checked against `sha256` when
/// GitHub says one, unpacked aside, set up by `ready`, then linked as `current`.
async fn install(
    name: &str,
    tag: &str,
    url: &str,
    sha256: Option<&str>,
    ready: impl AsyncFnOnce(&Path) -> Result<(), String>,
) -> Result<String, String> {
    let root = root_of(name);
    let dir = root.join(tag);
    if current(name).is_some_and(|c| c.file_name().is_some_and(|n| n == tag)) {
        return Ok(format!("{tag} is the newest, already here"));
    }
    let io = |e: std::io::Error| format!("{}: {e}", root.display());
    let aside = root.join("dl");
    let _ = tokio::fs::remove_dir_all(&aside).await;
    let _ = tokio::fs::remove_dir_all(&dir).await; // one that never became current
    tokio::fs::create_dir_all(aside.join("x")).await.map_err(io)?;
    let tgz = aside.join("release.tar.gz");
    download(url, &tgz, &|_, _| {}).await?;
    if let Some(want) = sha256 {
        let file = tgz.clone();
        let got = tokio::task::spawn_blocking(move || sha256_file(&file)).await.map_err(|e| e.to_string())?;
        if got.map_err(io)? != want {
            return Err("not the file GitHub lists (SHA-256 differs)".into());
        }
    }
    untar(&tgz, &aside.join("x")).await?;
    // the archive holds one folder
    let mut inside = tokio::fs::read_dir(aside.join("x")).await.map_err(io)?;
    let top = inside.next_entry().await.map_err(io)?.ok_or("an empty archive")?;
    // moved before it is set up: a Python environment keeps its own path
    tokio::fs::rename(top.path(), &dir).await.map_err(io)?;
    let _ = tokio::fs::remove_dir_all(&aside).await;
    if let Err(why) = ready(&dir).await {
        let _ = tokio::fs::remove_dir_all(&dir).await;
        return Err(why);
    }
    let next = root.join("next");
    let _ = tokio::fs::remove_file(&next).await;
    tokio::fs::symlink(tag, &next).await.map_err(io)?;
    tokio::fs::rename(&next, root.join("current")).await.map_err(io)?;
    Ok(format!("{tag} installed"))
}

async fn basalt(say: &(dyn Fn(&str) + Send + Sync)) -> Result<String, String> {
    let release = latest(BASALT).await?;
    let tag = tag_of(&release)?;
    let want = format!("basalt-{tag}-linux-x64.tar.gz");
    let assets = release["assets"].as_array().map(Vec::as_slice).unwrap_or_default();
    let asset = assets.iter().find(|a| a["name"] == want.as_str()).ok_or_else(|| format!("{tag} has no {want}"))?;
    let url = asset["browser_download_url"].as_str().unwrap_or("");
    let sha = asset["digest"].as_str().and_then(|d| d.strip_prefix("sha256:")).ok_or("no SHA-256 listed")?;
    say(&format!("basalt: {tag}…"));
    install("basalt", tag, url, Some(sha), async |dir| {
        run(dir, "uv", &["sync", "--frozen"]).await?;
        run(dir, "bin/basalt", &["--version"]).await?;
        run(dir, ".venv/bin/python", &["serve/server.py", "--help"]).await
    })
    .await
}

/// Strata's launcher as aipro writes it: set the model up once (Strata's own setup fetches its
/// engine and weights), then become its server. Usage: `<config-tag> <setup.py arguments…>`.
fn launcher(data: &Path) -> String {
    let data = data.to_string_lossy().replace('\'', r"'\''");
    format!(
        r#"#!/bin/sh
# Written by aipro --update-runtimes.
r=$(dirname "$(readlink -f "$0")"); d="$r"/terminal
cd "$d" || exit 1
tag=$1; shift
# No sudo, ever: setup.py offers to install system packages.
PATH="$r/.guard:$PATH"; export PATH
data='{data}'
STRATA_COMPONENTS_DIR="$data/components"; export STRATA_COMPONENTS_DIR
.venv/bin/python setup.py --setup --no-start --yes --no-browser --data-dir "$data" "$@" </dev/null &
c=$!; trap 'kill "$c" 2>/dev/null' TERM INT; wait "$c"; rc=$?; trap - TERM INT
[ "$rc" -eq 0 ] || exit "$rc"
host=127.0.0.1; port=8080
while [ $# -gt 0 ]; do
  case "$1" in --host) host=$2 ;; --port) port=$2 ;; esac
  shift
done
exec "$d/.venv/bin/python" "$d/serve/server.py" --engine strata \
  --config "$d/strata-$tag.json" --host "$host" --port "$port"
"#
    )
}

async fn strata(say: &(dyn Fn(&str) + Send + Sync)) -> Result<String, String> {
    let release = latest(STRATA).await?;
    let tag = tag_of(&release)?;
    let url = format!("https://github.com/{STRATA}/archive/refs/tags/{tag}.tar.gz");
    // its own data folder: a newer Strata never writes into another app's
    let data = root_of("strata").join("data");
    say(&format!("strata: {tag}…"));
    install("strata", tag, &url, None, async |dir| {
        use std::os::unix::fs::PermissionsExt as _;
        run(dir, "uv", &["venv", "--seed", "terminal/.venv"]).await?;
        run(&dir.join("terminal"), ".venv/bin/python", &["setup.py", "--help"]).await?;
        let io = |e: std::io::Error| format!("{}: {e}", dir.display());
        tokio::fs::create_dir_all(dir.join(".guard")).await.map_err(io)?;
        for (file, text) in [("llama-master-strata", launcher(&data)), (".guard/sudo", "#!/bin/sh\nexit 1\n".into())] {
            tokio::fs::write(dir.join(file), text).await.map_err(io)?;
            tokio::fs::set_permissions(dir.join(file), std::fs::Permissions::from_mode(0o755)).await.map_err(io)?;
        }
        Ok(())
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_tag_is_a_plain_folder_name() {
        assert_eq!(tag_of(&json!({ "tag_name": "v0.2.42" })), Ok("v0.2.42"));
        for bad in ["", "v../x", "v1/2", "latest"] {
            assert!(tag_of(&json!({ "tag_name": bad })).is_err(), "{bad}");
        }
    }
}

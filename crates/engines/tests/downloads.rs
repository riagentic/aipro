//! Downloads against a local HTTP server: a network drop resumes from the part, a cancel keeps the
//! part (the next try resumes it) until the model is dropped. A throwaway home; one test, as the
//! environment is set before anything reads it.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use aipro_engines::download::{download, downloading, drop_partial, entry_dir, fetch_entry};
use aipro_engines::run::Progress;
use aipro_media::catalog::{Engine, Entry};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

const N: usize = 200_000;
const HALF: usize = N / 2;

fn body() -> Vec<u8> {
    (0..N).map(|i| (i % 251) as u8).collect()
}

/// The same name, re-uploaded: same size, other bytes.
fn body_b() -> Vec<u8> {
    (0..N).map(|i| (i % 253) as u8).collect()
}

/// Requests seen: (path, range header, if-range header).
type Seen = Arc<Mutex<Vec<(String, Option<String>, Option<String>)>>>;

/// `/drop`: the first answer breaks off halfway · `/stall`: halfway, then nothing · `/resume`: the
/// first answer stalls halfway. A range always gets the rest. `/wrong`: a whole file of the wrong
/// size (all of it arrives, it is not the file the catalog lists). `/changed`: the file is
/// re-uploaded between the halves, the new version answering whole (`etag` it holds the version).
async fn serve(seen: Seen) -> String {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move {
        while let Ok((mut c, _)) = l.accept().await {
            let seen = seen.clone();
            tokio::spawn(async move {
                let mut req = vec![];
                let mut b = [0u8; 1024];
                while !req.ends_with(b"\r\n\r\n") {
                    let n = c.read(&mut b).await.unwrap();
                    assert!(n > 0);
                    req.extend_from_slice(&b[..n]);
                }
                let req = String::from_utf8_lossy(&req).to_string();
                let path = req.split(' ').nth(1).unwrap().to_string();
                let range = req.lines().find_map(|l| l.strip_prefix("range: ").map(String::from));
                let since = req.lines().find_map(|l| l.strip_prefix("if-range: ").map(String::from));
                seen.lock().unwrap().push((path.clone(), range.clone(), since.clone()));
                let data = body();
                if path == "/changed" {
                    // Re-uploaded between the halves: a server holding another version answers the
                    // whole of it to a range asked for under the old one.
                    let (data, tag, half) = match since {
                        Some(_) => (body_b(), "\"v2\"", N),
                        None => (body(), "\"v1\"", HALF),
                    };
                    let head =
                        format!("HTTP/1.1 200 OK\r\ncontent-length: {N}\r\netag: {tag}\r\nconnection: close\r\n\r\n");
                    c.write_all(head.as_bytes()).await.unwrap();
                    c.write_all(&data[..half]).await.unwrap();
                    c.flush().await.unwrap();
                    return;
                }
                if path == "/416" {
                    // a part the file has nothing at: no such range, then the whole file
                    let head = if range.is_some() {
                        "HTTP/1.1 416 Range Not Satisfiable\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                            .to_string()
                    } else {
                        format!("HTTP/1.1 200 OK\r\ncontent-length: {N}\r\nconnection: close\r\n\r\n")
                    };
                    c.write_all(head.as_bytes()).await.unwrap();
                    if range.is_none() {
                        c.write_all(&data).await.unwrap();
                    }
                    return;
                }
                if let Some(r) = range {
                    let from: usize = r.trim_start_matches("bytes=").trim_end_matches('-').parse().unwrap();
                    let head = format!(
                        "HTTP/1.1 206 Partial Content\r\ncontent-length: {}\r\ncontent-range: bytes {from}-{}/{N}\r\nconnection: close\r\n\r\n",
                        N - from,
                        N - 1
                    );
                    c.write_all(head.as_bytes()).await.unwrap();
                    c.write_all(&data[from..]).await.unwrap();
                    return;
                }
                if path == "/wrong" {
                    let head = format!("HTTP/1.1 200 OK\r\ncontent-length: {HALF}\r\nconnection: close\r\n\r\n");
                    c.write_all(head.as_bytes()).await.unwrap();
                    c.write_all(&data[..HALF]).await.unwrap();
                    return;
                }
                let head = format!("HTTP/1.1 200 OK\r\ncontent-length: {N}\r\nconnection: close\r\n\r\n");
                c.write_all(head.as_bytes()).await.unwrap();
                c.write_all(&data[..HALF]).await.unwrap();
                c.flush().await.unwrap();
                if path != "/drop" {
                    tokio::time::sleep(Duration::from_secs(60)).await;
                }
            });
        }
    });
    at
}

fn entry(id: &str, url: String) -> Entry {
    Entry {
        id: id.into(),
        engine: Engine::Llama,
        tasks: vec![],
        repo: String::new(),
        file: "x.bin".into(),
        size_b: N as u64,
        params: String::new(),
        quant: String::new(),
        family: String::new(),
        url: Some(url),
        also: None,
        langs: None,
        by: None,
        snaps: None,
        needs: None,
        media: None,
    }
}

fn part(e: &Entry) -> PathBuf {
    entry_dir(e).join("x.bin.part")
}

#[test]
fn downloads() {
    let root = std::env::temp_dir().join(format!("aipro-engines-dl-{}", std::process::id()));
    struct Gone(PathBuf);
    impl Drop for Gone {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _gone = Gone(root.clone());
    // SAFETY: the only test of this binary, before its runtime starts.
    unsafe { std::env::set_var("AIPRO_HOME", root.join("home")) };
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let seen: Seen = Arc::default();
        let at = serve(seen.clone()).await;

        // a network drop: resumed from the part, whole in the end
        let dest = root.join("a/x.bin");
        let got = Mutex::new(vec![]);
        download(&format!("{at}/drop"), &dest, &|n, t| got.lock().unwrap().push((n, t))).await.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), body());
        assert!(!root.join("a/x.bin.part").exists());
        assert_eq!(
            *seen.lock().unwrap(),
            [("/drop".into(), None, None), ("/drop".into(), Some(format!("bytes={HALF}-")), None)],
            "a server that gives no version: resumed, as before"
        );
        assert_eq!(got.lock().unwrap().last(), Some(&(N as u64, N as u64)));

        // cancelled: the part stays for the next try, which resumes it
        let e = entry("resume", format!("{at}/resume"));
        let said: Arc<Mutex<Vec<Progress>>> = Arc::default();
        let s = said.clone();
        let show = downloading(Arc::new(move |p| s.lock().unwrap().push(p)), "x.bin".into());
        assert!(tokio::time::timeout(Duration::from_secs(1), fetch_entry(&e, &show)).await.is_err());
        assert_eq!(std::fs::metadata(part(&e)).unwrap().len(), HALF as u64);
        let p = said.lock().unwrap()[0].clone();
        assert_eq!((p.p.phase.as_deref(), p.p.note.as_deref()), (Some("download"), Some("x.bin · 0.00 of 0.00 GB")));
        assert!(p.p.pct.is_some_and(|x| x > 0.0 && x <= 0.5), "{p:?}");
        let path = fetch_entry(&e, &show).await.unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body());
        assert_eq!(seen.lock().unwrap().last().unwrap().1, Some(format!("bytes={HALF}-")));

        // re-uploaded between the halves: the half is not spliced onto the new version
        let dest = root.join("c/x.bin");
        download(&format!("{at}/changed"), &dest, &|_, _| {}).await.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), body_b(), "the whole new version, never a mix");
        assert!(!root.join("c/x.bin.part").exists() && !root.join("c/x.bin.part.etag").exists());
        assert_eq!(
            seen.lock().unwrap().iter().filter(|s| s.0 == "/changed").cloned().collect::<Vec<_>>(),
            [
                ("/changed".into(), None, None),
                ("/changed".into(), Some(format!("bytes={HALF}-")), Some("\"v1\"".into()))
            ]
        );

        // a part the server has nothing for: dropped, and the file fetched whole
        let dest = root.join("d/x.bin");
        std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
        std::fs::write(format!("{}.part", dest.display()), [0u8; 10]).unwrap();
        download(&format!("{at}/416"), &dest, &|_, _| {}).await.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), body());
        assert_eq!(
            seen.lock().unwrap().iter().filter(|s| s.0 == "/416").map(|s| s.1.clone()).collect::<Vec<_>>(),
            [Some("bytes=10-".to_string()), None],
            "the dead part is not asked for again"
        );

        // the server's copy is not the catalog's: refused, and not kept as if it were the model
        let e = entry("wrong", format!("{at}/wrong"));
        let err = fetch_entry(&e, &|_, _| {}).await.unwrap_err();
        assert!(err.contains("not the"), "{err}");
        assert!(!entry_dir(&e).join("x.bin").exists(), "a file of the wrong size is not the model");

        // one download per model: a second caller joins the first; the model dropped, its files go
        let e = entry("stall", format!("{at}/stall"));
        let before = seen.lock().unwrap().len();
        let both = async { tokio::join!(fetch_entry(&e, &|_, _| {}), fetch_entry(&e, &|_, _| {})) };
        tokio::pin!(both);
        assert!(tokio::time::timeout(Duration::from_secs(1), &mut both).await.is_err());
        assert_eq!(seen.lock().unwrap().len(), before + 1, "one request for both callers");
        assert!(part(&e).exists());
        // still being fetched: another caller's cancel leaves its files
        drop_partial(&e, &[]).await;
        assert!(part(&e).exists(), "another caller's download was deleted");
    });
    rt.block_on(async {
        let e = entry("stall", String::new());
        drop_partial(&e, &[]).await;
        assert!(!entry_dir(&e).exists());
        // a whole model stays: only its companion was being fetched
        std::fs::create_dir_all(entry_dir(&e)).unwrap();
        std::fs::write(entry_dir(&e).join("x.bin"), body()).unwrap();
        drop_partial(&e, &[]).await;
        assert!(entry_dir(&e).join("x.bin").exists(), "a cancel deleted a whole model");
    });
    drop(rt);
}

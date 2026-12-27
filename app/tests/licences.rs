// `aipro --licences`: what the program must carry, and still true of what it is built from.
use std::process::Command;

#[test]
fn licences_are_printed_and_match_the_lock_file() {
    let out = Command::new(env!("CARGO_BIN_EXE_aipro")).arg("--licences").output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    let lock = include_str!("../../Cargo.lock");
    let stale = "stale: run `python3 scripts/licences.py`";
    let locked = lock.matches("[[package]]").count();
    assert!(text.contains(&format!("Cargo.lock ({locked} packages)")), "{stale}");
    // the list alone: the texts below it have lists of their own
    let list = text.split("====").next().unwrap();
    let listed: Vec<_> = list.lines().filter_map(|l| l.strip_prefix("- ")?.split_once(": ")).map(|x| x.0).collect();
    assert!(listed.len() > 100);
    for (name, version) in listed.iter().map(|x| x.split_once(' ').unwrap()) {
        assert!(lock.contains(&format!("name = \"{name}\"\nversion = \"{version}\"\n")), "{name} {version}: {stale}");
    }
    assert!(text.contains("Permission is hereby granted") && text.contains("TERMS AND CONDITIONS"));
}

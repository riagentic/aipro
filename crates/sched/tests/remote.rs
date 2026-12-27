//! tests/remote.test.ts (the pure parts; `brokerFor` and the remote cell's `addApp` come with the
//! broker).

use aipro_sched::remote::*;
use serde_json::{Value, json};

#[test]
fn remote_names_app_at_machine_never_a_local_apps() {
    assert_eq!(bad_name("isay@laptop"), None);
    assert!(bad_name("isay").is_some());
    assert!(bad_name("Isay@laptop").is_some());
    assert!(bad_name("a@b@c").is_some());
    assert!(is_remote("gn@desk-2"));
    assert!(!is_remote("gn"));
}

#[test]
fn keys_only_the_hash_is_kept_a_key_finds_its_app() {
    // fresh keys: hex of 32 random bytes (any bytes do here)
    let key = hex(&[7; 32]);
    let other = hex(&[9; 32]);
    assert!(key.len() == 64 && key.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
    let keys = [
        Key { app: "isay@laptop".into(), hash: hash_key(&key), at: 1 },
        Key { app: "gn@desk".into(), hash: hash_key(&hex(&[8; 32])), at: 2 },
    ];
    assert_eq!(app_of(&keys, &key).as_deref(), Some("isay@laptop"));
    assert_eq!(app_of(&keys, &other), None);
    assert_eq!(app_of(&keys, "short"), None);
    assert_eq!(app_of(&[], &key), None);
    // SHA-256, as crypto.subtle has it
    assert_eq!(hash_key("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

const fn user<'a>(id: &'a str, role: &'a str) -> Option<User<'a>> {
    Some(User { id, role: Some(role) })
}

#[test]
fn caller_may_the_door_speaks_for_remote_apps_only() {
    let d = user("aipro-remote", "door");
    let task: Value = json!({ "task": "text" });
    assert!(caller_may(d, "ask", &[json!("isay@laptop"), task.clone()]));
    assert!(!caller_may(d, "ask", &[json!("isay"), task.clone()])); // a local app's name
    assert!(caller_may(d, "dropApp", &[json!("isay@laptop")]));
    assert!(!caller_may(d, "dropApp", &[json!("isay")]));
    assert!(caller_may(d, "dropQueued", &[json!("isay@laptop")]));
    assert!(!caller_may(d, "dropQueued", &[json!("isay")]));
    assert!(!caller_may(d, "forgetApp", &[json!("isay@laptop")]));
    assert!(!caller_may(d, "setMaxParallel", &[json!(2)]));
    assert!(caller_may(d, "cancel", &[json!("q1")]));
    // a remote app at the door: itself only
    let r = user("isay@laptop", "app");
    assert!(caller_may(r, "connect", &[json!("isay@laptop"), task.clone()]));
    assert!(!caller_may(r, "connect", &[json!("gn@desk"), task]));
    assert!(!caller_may(r, "dropApp", &[json!("isay@laptop")]));
    // an unknown role: nothing
    assert!(!caller_may(user("x", "viewer"), "capabilities", &[]));
}

#[test]
fn may_touch_an_app_its_own_the_door_remote_apps_the_panel_any() {
    assert!(may_touch(user("app-a", "app"), "app-a"));
    assert!(!may_touch(user("app-a", "app"), "app-b"));
    assert!(!may_touch(user("isay@laptop", "app"), "gn@desk"));
    assert!(may_touch(user("aipro-remote", "door"), "isay@laptop"));
    assert!(!may_touch(user("aipro-remote", "door"), "app-a"));
    assert!(may_touch(None, "app-a"));
    assert!(!may_touch(user("x", "viewer"), "x"));
}

#[test]
fn at_door_a_keyed_remote_app_as_itself_nobody_else() {
    let r = user("isay@laptop", "app");
    let (task, v) = (json!({ "task": "text" }), json!({ "v": 1 }));
    assert!(at_door(r, "ask", &[json!("isay@laptop"), task.clone(), v.clone()]));
    assert!(!at_door(r, "ask", &[json!("gn@desk"), task, v]));
    assert!(at_door(r, "capabilities", &[]));
    assert!(!at_door(None, "capabilities", &[])); // no key, no call
}

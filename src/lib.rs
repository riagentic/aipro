//! aipro, the provider: one process owns every AI model on this machine and
//! serves other apps. Its cells (the state, and the only ways to change it)
//! and its panel, where its owner watches and steers it.
pub mod boot;
pub mod broker;
pub mod busy;
pub mod door;
pub mod links;
pub mod pool;
pub mod remote;
pub mod runs;
pub mod ui;
pub mod world;

pub use ui::App;

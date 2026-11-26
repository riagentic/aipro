//! aipro, the provider: one process owns every AI model on this machine and
//! serves other apps. Its cells (the state, and the only ways to change it)
//! and its panel, where its owner watches and steers it.
pub mod broker;
pub mod pool;
pub mod remote;
pub mod ui;

pub use ui::App;

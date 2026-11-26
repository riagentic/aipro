// The app on Android (`ax build --android`): the same window and cell as
// `main.rs`, hosted by the system WebView. Other systems build none of it.
#![cfg(target_os = "android")]

aio_shell::android_app!(aio_shell::android::App {
    config: || aio::config!(),
    version: aio::app_version!(),
    root: app::App,
    window: aio_shell::Window::default(),
    setup: |cfg, dirs| {
        use app::ui::cells::{broker, pool, remote};
        // As main.rs boots them (app::boot), the busy icon aside: Android has no tray.
        let cells = app::boot::boot(cfg, dirs)?;
        _ = pool::SOURCE.set(aio::Source::Local(cells.pool));
        _ = broker::SOURCE.set(cells.broker);
        _ = remote::SOURCE.set(aio::Source::Local(cells.remote));
        Ok(())
    },
});

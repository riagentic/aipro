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
        _ = pool::SOURCE.set(aio::Source::for_app(cfg, dirs)?);
        _ = broker::SOURCE.set(aio::Source::for_app(cfg, dirs)?);
        _ = remote::SOURCE.set(aio::Source::for_app(cfg, dirs)?);
        Ok(())
    },
});

//! The model server's start on this PC's real `llama-server` and cards, with a stand-in model.
//!
//! Runs only when `CLIPPY_CLAPPY_TEST_MODEL` names a .gguf (any small one: the answers are not
//! read) and `llama-server.exe` is installed under `%LOCALAPPDATA%\ClippyClappy\llama`:
//!
//! ```text
//! $env:CLIPPY_CLAPPY_TEST_MODEL = 'C:\tmp\tiny.gguf'; cargo test --test server_live -- --ignored --test-threads 1
//! ```
//!
//! It uses its own port, never 8080, so a program that talks to the real server meets none of it.
//! Its last step ends every installed server that runs, the real one on 8080 included.

use clippy_clappy::local_server::{
    self, DEVICE_ENV, LocalModelAssets, ManagedLlamaServer, Placement,
};
use clippy_clappy::transport::HttpClient;
use std::path::PathBuf;
use std::time::Duration;

const PORT: u16 = 8187;

fn assets() -> Option<LocalModelAssets> {
    let model = PathBuf::from(std::env::var_os("CLIPPY_CLAPPY_TEST_MODEL")?);
    let server_exe = local_server::installed_server_exe()?;
    model.is_file().then(|| LocalModelAssets {
        server_exe,
        model_gguf: model,
        mmproj_gguf: None,
        draft_gguf: None,
        lora_gguf: None,
        model_name: "stand-in".into(),
    })
}

fn answers(port: u16) -> bool {
    let body = r#"{"model":"local","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"stream":false}"#;
    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    matches!(
        HttpClient::new(true).post_json(&url, &[], body, Duration::from_secs(30)),
        Ok((200, _))
    )
}

/// Both placements in one test: the device is asked through the environment, which two tests
/// running side by side would change under each other.
#[test]
#[ignore = "needs CLIPPY_CLAPPY_TEST_MODEL and the installed llama-server"]
fn the_server_starts_on_one_card_or_on_the_cpu_and_stops() {
    let Some(assets) = assets() else {
        eprintln!("skipped: no CLIPPY_CLAPPY_TEST_MODEL or no installed llama-server");
        return;
    };

    // SAFETY: this test binary's one test; nothing else reads the environment meanwhile.
    unsafe { std::env::remove_var(DEVICE_ENV) };
    let cards = local_server::list_devices(&assets.server_exe);
    let screen = local_server::display_adapter();
    eprintln!("cards: {cards:?}; the screen is on {screen:?}; needs {} MiB", local_server::need_mib(&assets));

    let on_default = ManagedLlamaServer::start(&assets, PORT, 4096).expect("the server starts");
    eprintln!("default placement: {}", on_default.placement.words());
    if let Some(first) = cards.first() {
        // a model this small fits wherever there is a card: it is on exactly one, the screen's
        let Placement::Card(card) = &on_default.placement else {
            panic!("a card is listed ({first:?}) and the stand-in went to {:?}", on_default.placement);
        };
        assert!(cards.contains(card), "{card:?} is one of the listed cards");
        if let Some(name) = &screen
            && cards.iter().any(|c| &c.name == name)
        {
            assert_eq!(&card.name, name, "the screen's card");
        }
    } else {
        assert!(matches!(on_default.placement, Placement::Cpu { .. }));
    }
    assert!(local_server::health_ok(PORT));
    assert!(answers(PORT), "a chat completion comes back");
    assert!(local_server::server_idle(PORT), "idle once it has answered");
    drop(on_default);
    assert!(!local_server::health_ok(PORT), "gone with its handle");

    // SAFETY: as above.
    unsafe { std::env::set_var(DEVICE_ENV, "cpu") };
    let on_cpu = ManagedLlamaServer::start(&assets, PORT, 4096).expect("the server starts on the CPU");
    assert_eq!(on_cpu.placement.device(), "cpu");
    assert!(answers(PORT), "a chat completion comes back from the CPU");
    drop(on_cpu);

    // a detached one is found by its program file and ended
    let detached = ManagedLlamaServer::start_detached(&assets, PORT, 4096).expect("the detached server starts");
    detached.detach();
    assert!(local_server::health_ok(PORT));
    assert_eq!(local_server::running_state().map(|(device, _, _)| device).as_deref(), Some("cpu"));
    assert_eq!(local_server::stop_installed_server(), 1);
    assert!(!local_server::health_ok(PORT), "stopped");
    assert!(local_server::running_state().is_none(), "its note is gone with it");
    // SAFETY: as above.
    unsafe { std::env::remove_var(DEVICE_ENV) };
}

//! Ultimate hybrid desktop-control engine (GUI-Owl-1.5 + OpenDive + Skydive):
//! - 0-ms local reflexes before any model call (open apps, URLs, search, scroll, shortcuts)
//! - Managed local Vulkan `llama-server` auto-start (zero flashing windows) + KV prefix warmup
//! - Persistent WGC capture (~17 ms on 2880x1800, 28-px ViT patch aligned) + privacy blackout
//! - Magnetic UIA Snap (~2 ms) + 2x Native-Res Zoom-In Crop Refinement (<3 ms crop + 1-shot refine)
//! - Direct UIA InvokePattern + `wait_for` + screen-change settle detection + stuck-loop self-recovery.

use crate::actions::{self, ActionHooks};
use crate::capture::{self, FramePoll, Monitor, Rect, ScreenStream, monitors};
use crate::composer::FloatingComposer;
use crate::config::{BackendKind, RunConfig, Speed};
use crate::draw;
use crate::ground;
use crate::local_server::{self, DEFAULT_LOCAL_PORT, ManagedLlamaServer};
use crate::marks;
use crate::overlay::{ClappyOverlay, OverlayHandle, Shape, StatusMode, verify_live_window};
use crate::planner;
use crate::playbook;
use crate::providers::{
    self, PlanSlot, ResolvedBackend, ToolResultMsg, TurnFrame, UiaPick, VisionModelSession,
    lazy::LazySession,
};
use crate::reflex::{self, Intent};
use crate::rl;
use crate::takeover::{TakeoverEvent, TakeoverHandle, TakeoverWatch};
use crate::tools::{ToolCall, execute_tool};
use crate::providers::claude_cli::ClaudeCliSession;
use crate::ears::{Attention, Said, VoiceEvent, VoiceListener};
use crate::voice::{Speaker, SpeakerHandle};
use crate::watcher::ActivityWatcher;
use crate::wincmd;
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};
use std::sync::mpsc;
use std::time::{Duration, Instant};

struct ReflexHooks {
    overlay: OverlayHandle,
}

impl ActionHooks for ReflexHooks {
    fn before_point(&mut self, x: i32, y: i32, label: &str) {
        self.overlay.set_status(StatusMode::Acting, label);
        self.overlay.click_ripple(x, y, label);
    }
    fn status(&mut self, text: &str) {
        self.overlay.set_status(StatusMode::Acting, text);
    }
}

/// Structured live task events emitted by `execute_task_events` (used by both CLI and `--rpc`).
#[derive(Clone, Debug)]
pub enum TaskEvent {
    Status(String),
    Token(String),
    Action {
        text: String,
        ms: u128,
        tier: &'static str,
    },
    Blocked(String),
    Reply {
        text: String,
        ms: u128,
        tier: &'static str,
    },
}

/// Resolve backend; if local server isn't running yet and `auto_server` is enabled with installed
/// Vulkan `llama-server` + GGUF model, launch it cleanly in the background (`CREATE_NO_WINDOW`).
pub fn resolve_or_boot_backend(cfg: &RunConfig) -> Result<(ResolvedBackend, Option<ManagedLlamaServer>), String> {
    if let Ok(resolved) = providers::resolve_backend(cfg) {
        // If Auto resolved to a cloud key while local installed assets exist AND no explicit --endpoint was given:
        if cfg.backend == BackendKind::Auto
            && cfg.endpoint.is_none()
            && !resolved.is_local
            && cfg.auto_server
            && let Some(mut assets) = local_server::find_installed_assets()
        {
            if let Some(lora) = &cfg.lora {
                assets.lora_gguf = Some(lora.clone());
            }
            worth_starting(cfg, &assets)?;
            return boot_managed_server(assets, cfg.model.as_deref());
        }
        return Ok((resolved, None));
    }

    if cfg.auto_server
        && matches!(cfg.backend, BackendKind::Auto | BackendKind::Local)
        && cfg.endpoint.is_none()
        && let Some(mut assets) = local_server::find_installed_assets()
    {
        if let Some(lora) = &cfg.lora {
            assets.lora_gguf = Some(lora.clone());
        }
        worth_starting(cfg, &assets)?;
        return boot_managed_server(assets, cfg.model.as_deref());
    }

    providers::resolve_backend(cfg).map(|r| (r, None))
}

/// With another program filling the card the model would run on the CPU, many times slower than
/// asking Claude: where Claude may be asked it is not started.
fn worth_starting(cfg: &RunConfig, assets: &local_server::LocalModelAssets) -> Result<(), String> {
    if !cfg.ask_claude || std::env::var_os(local_server::DEVICE_ENV).is_some() || providers::claude_cli::program().is_none() {
        return Ok(());
    }
    match local_server::placement_now(assets) {
        local_server::Placement::Cpu { why } => Err(format!("not started on the CPU: {why}")),
        local_server::Placement::Card(_) => Ok(()),
    }
}

fn boot_managed_server(
    assets: local_server::LocalModelAssets,
    override_model: Option<&str>,
) -> Result<(ResolvedBackend, Option<ManagedLlamaServer>), String> {
    let t0 = Instant::now();
    let lora_note = assets
        .lora_gguf
        .as_ref()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .map(|n| format!(" + lora:{n}"))
        .unwrap_or_default();
    eprintln!(
        "[server] starting local Vulkan llama-server ({}{}) on 127.0.0.1:{DEFAULT_LOCAL_PORT}...",
        assets.model_name, lora_note
    );
    let srv = ManagedLlamaServer::start(&assets, DEFAULT_LOCAL_PORT, assets.ctx_size())?;
    let model = override_model
        .map(str::to_string)
        .unwrap_or_else(|| srv.model_name.clone());
    eprintln!(
        "[server] ready in {} ms on {}",
        t0.elapsed().as_millis(),
        srv.placement.words()
    );
    let resolved = ResolvedBackend {
        kind: BackendKind::Local,
        label: format!("llama.cpp ({model}{lora_note})"),
        endpoint: srv.endpoint.clone(),
        model,
        api_key: None,
        is_local: true,
    };
    Ok((resolved, Some(srv)))
}

/// Start a persistent local Vulkan `llama-server` daemon (`--server-start`) and pre-warm its
/// KV slots so the first task answers instantaneously.
pub fn start_local_server_detached(lora: Option<&std::path::Path>) -> Result<(), String> {
    let mut assets = local_server::find_installed_assets();
    if let (Some(a), Some(l)) = (assets.as_mut(), lora) {
        a.lora_gguf = Some(l.to_path_buf());
    }
    if local_server::health_ok(DEFAULT_LOCAL_PORT) {
        // A server put on the CPU because the card was full moves to the card once the model
        // fits there, and only while it is answering nobody.
        let on_cpu = local_server::running_state().is_some_and(|(device, _, _)| device == "cpu");
        let card = assets
            .as_ref()
            .filter(|_| on_cpu)
            .map(local_server::placement_now)
            .filter(|p| matches!(p, local_server::Placement::Card(_)));
        if card.is_none() || !local_server::server_idle(DEFAULT_LOCAL_PORT) {
            println!("Local llama-server is already running on http://127.0.0.1:{DEFAULT_LOCAL_PORT}");
            return Ok(());
        }
        local_server::stop_installed_server();
    }
    let assets = assets.ok_or_else(local_server::install_gap)?;
    let t0 = Instant::now();
    // the server outlives this program: it must not hold the pipes this program was given
    local_server::keep_std_handles_from_children();
    let srv = ManagedLlamaServer::start_detached(&assets, DEFAULT_LOCAL_PORT, assets.ctx_size())?;
    let endpoint = srv.endpoint.clone();
    let model = srv.model_name.clone();
    println!(
        "Started local llama-server ({}) on http://127.0.0.1:{} in {} ms on {}",
        srv.model_name,
        srv.port,
        t0.elapsed().as_millis(),
        srv.placement.words()
    );
    srv.detach();
    // Pre-warm Slot 0 (vision) + Slot 1 (planner.txt) right after boot so the first command hits
    // a hot KV cache instead of paying cold prefill.
    let lora_note = assets
        .lora_gguf
        .as_ref()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .map(|n| format!(" + lora:{n}"))
        .unwrap_or_default();
    let resolved = ResolvedBackend {
        kind: BackendKind::Local,
        label: format!("llama.cpp ({model}{lora_note})"),
        endpoint,
        model,
        api_key: None,
        is_local: true,
    };
    if let Ok(sess) = providers::open_http_session(&resolved, true) {
        sess.warmup_cache();
    }
    Ok(())
}

/// End the installed model server (`--server-stop`): its card memory is free at once.
pub fn stop_local_server() -> Result<(), String> {
    match local_server::stop_installed_server() {
        0 => println!("No local llama-server of Clippy Clappy's is running"),
        n => println!("Stopped local llama-server ({n} process{})", if n == 1 { "" } else { "es" }),
    }
    Ok(())
}

/// Main entrypoint: runs 0-ms reflexes immediately, otherwise boots/connects the local Vulkan or
/// cloud vision model and runs the hybrid Magnetic-Snap + Zoom-Refine control loop.
pub fn run(mut cfg: RunConfig) -> Result<(), String> {
    if cfg.once
        && !cfg.windows.is_empty()
        && let Some(prompt) = &cfg.initial_prompt
    {
        return run_in_window(&cfg, prompt);
    }

    if cfg.once
        && cfg.use_reflexes
        && let Some(prompt) = &cfg.initial_prompt
        && let Some(res) = answer_file_search(prompt, cfg.dry_run)
    {
        let (shown, said, ms) = res?;
        println!("[files {ms}ms] {shown}");
        if cfg.speak_replies {
            let sp = Speaker::start();
            sp.handle().speak_and_wait(&said, Duration::from_secs(15));
        }
        return Ok(());
    }

    // `--once` commands about the window's own controls finish here, before any model boots.
    if cfg.once
        && cfg.use_reflexes
        && let Some(prompt) = cfg.initial_prompt.clone()
        && crate::camera::parse(&prompt).is_none()
        && wincmd::plausible(&prompt)
    {
        let mons = monitors();
        let monitor = mons
            .get(cfg.monitor_index)
            .or_else(|| mons.first())
            .cloned()
            .ok_or("no monitors found")?;
        let takeover = TakeoverWatch::start()?;
        let mut hooks = ReflexHooks {
            overlay: OverlayHandle::disabled(),
        };
        let t0 = Instant::now();
        let out = wincmd::run(
            &prompt,
            &mut wincmd::Exec {
                monitor: monitor.rect,
                scale: monitor.scale,
                speed: cfg.speed,
                takeover: &takeover.handle(),
                extra_private: &cfg.extra_private,
                dry_run: cfg.dry_run,
                hooks: &mut hooks,
            },
        );
        if !out.done.is_empty() {
            println!("[window {}ms] {}", t0.elapsed().as_millis(), out.summary());
        }
        match out.failed {
            Some(wincmd::Fail::Missing(_)) if out.done.is_empty() => {}
            Some(fail) => return Err(fail.text().to_string()),
            None if out.done.is_empty() => {}
            None => match out.rest {
                Some(rest) => cfg.initial_prompt = Some(rest),
                None => {
                    if cfg.speak_replies {
                        let sp = Speaker::start();
                        sp.handle().speak_and_wait(&out.summary(), Duration::from_secs(15));
                    }
                    return Ok(());
                }
            },
        }
    }

    if cfg.once
        && cfg.use_reflexes
        && let Some(prompt) = &cfg.initial_prompt
        && !wincmd::names_a_field(prompt)
        && crate::camera::parse(prompt).is_none()
        && let Some(plan) = reflex::plan(prompt)?
    {
        let mons = monitors();
        let monitor = mons
            .get(cfg.monitor_index)
            .or_else(|| mons.first())
            .cloned()
            .ok_or("no monitors found")?;
        let takeover = TakeoverWatch::start()?;
        let tk = takeover.handle();
        let mut hooks = ReflexHooks {
            overlay: OverlayHandle::disabled(),
        };
        let t0 = Instant::now();
        let out = actions::run_batch(
            &plan.actions,
            monitor.rect,
            cfg.speed,
            &tk,
            &cfg.extra_private,
            cfg.dry_run,
            &mut hooks,
        );
        if let Some(err) = out.stopped {
            return Err(err);
        }
        println!("[reflex {}ms] {}", t0.elapsed().as_millis(), plan.summary);
        if cfg.speak_replies {
            let sp = Speaker::start();
            sp.handle().speak_and_wait(&plan.summary, Duration::from_secs(15));
        }
        return Ok(());
    }

    // Ultra-fast `--once --inspect-hwnd <N>` path (e.g. from Click to Do "What's it doing?"):
    // Skips WGC setup, screen capture, and warmup completely; boots llama-server detached if needed
    // so repeat inspections finish in ~1-2 s instead of rebooting every time!
    if cfg.once
        && let Some(target_hwnd) = cfg.inspect_hwnd
    {
        let snap = crate::agent_inspect::inspect_window(Some(target_hwnd), 0, &cfg.extra_private)?;
        let ask = cfg
            .initial_prompt
            .as_deref()
            .unwrap_or("What is this agent or window working on right now? Give a brief TLDR.");
        if cfg.auto_server
            && matches!(cfg.backend, BackendKind::Auto | BackendKind::Local)
            && !local_server::health_ok(DEFAULT_LOCAL_PORT)
            && let Some(assets) = local_server::find_installed_assets()
            && let Ok(srv) = local_server::ManagedLlamaServer::start_detached(
                &assets,
                DEFAULT_LOCAL_PORT,
                assets.ctx_size(),
            )
        {
            srv.detach();
        }
        let (reply, llm_ms) = match resolve_or_boot_backend(&cfg) {
            Ok((res, _keep_srv_alive)) => match providers::open_http_session(&res, cfg.local_only) {
                Ok(mut sess) => {
                    let mut sink = |_c: &str| {};
                    match sess.tldr_reply(&snap.to_tldr_prompt(ask), &mut sink) {
                        Ok(pair) => pair,
                        Err(e) => {
                            eprintln!("[inspect] llm fallback: {e}");
                            (crate::agent_inspect::heuristic_tldr(&snap), 0)
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[inspect] session fallback: {e}");
                    (crate::agent_inspect::heuristic_tldr(&snap), 0)
                }
            },
            Err(e) => {
                eprintln!("[inspect] backend fallback: {e}");
                (crate::agent_inspect::heuristic_tldr(&snap), 0)
            }
        };
        println!(
            "[inspect extract={}ms ({}) llm={}ms] {}",
            snap.extract_ms, snap.source, llm_ms, reply
        );
        let mons = monitors();
        let overlay = if cfg.use_overlay
            && let Some(mon) = mons.get(cfg.monitor_index).or_else(|| mons.first())
        {
            let ov = ClappyOverlay::start(mon.rect, mon.scale);
            ov.handle().set_status(StatusMode::Listening, "TLDR");
            ov.handle().set_caption(&reply);
            Some(ov)
        } else {
            None
        };
        if cfg.speak_replies {
            let sp = Speaker::start();
            sp.handle().speak_and_wait(&reply, Duration::from_secs(15));
        } else if overlay.is_some() {
            std::thread::sleep(Duration::from_secs(4));
        }
        return Ok(());
    }

    crate::apps::prewarm();
    // A cloud model or a named server that can't be used is said at the start; the local one is
    // loaded when a command needs it.
    let cloud = !matches!(cfg.backend, BackendKind::Auto | BackendKind::Local) || cfg.endpoint.is_some();
    let mut session = LazySession::new(cfg.clone());
    if cloud {
        providers::resolve_backend(&cfg)?;
        session.ensure()?;
    } else if !cfg.once {
        session.prepare();
    }
    let mut stream = ScreenStream::open(
        cfg.monitor_index,
        cfg.max_edge,
        cfg.jpeg_quality,
        cfg.extra_private.clone(),
    )?;
    let monitor = stream.monitor().clone();
    let watcher = ActivityWatcher::start(cfg.extra_private.clone());

    let overlay = if cfg.use_overlay {
        ClappyOverlay::start(monitor.rect, monitor.scale)
    } else {
        ClappyOverlay::disabled()
    };
    let ov = overlay.handle();
    ov.set_status(StatusMode::Listening, session.label());

    let takeover = TakeoverWatch::start()?;
    let tk = takeover.handle();
    let ov_cb = ov.clone();
    tk.set_callback(move |ev| match ev {
        TakeoverEvent::Paused(why) => {
            eprintln!("[takeover] paused: {why} (type 'resume' or enter a new instruction)");
            ov_cb.set_status(StatusMode::Paused, why);
        }
        TakeoverEvent::Killed(why) => {
            eprintln!("[takeover] KILLED: {why}");
            ov_cb.set_status(StatusMode::Stopped, why);
        }
        TakeoverEvent::None => {}
    });

    eprintln!(
        "[ready] {} · {}x{} @ {}% DPI · snap={} · zoom={} · reflexes={} · local_only={}",
        session.label(),
        monitor.rect.w(),
        monitor.rect.h(),
        monitor.scale,
        cfg.magnetic_snap,
        cfg.zoom_refine,
        cfg.use_reflexes,
        cfg.local_only
    );

    let speaker = if cfg.speak_replies {
        Some(Speaker::start())
    } else {
        None
    };
    let spk = speaker.as_ref().map(Speaker::handle);

    let (steer_tx, steer_rx) = mpsc::channel::<String>();
    let _composer = if !cfg.once && cfg.use_composer {
        // Started without a terminal (at sign-in), nobody reads what is printed.
        let ov_bar = ov.clone();
        Some(FloatingComposer::start(monitor.rect, monitor.scale, steer_tx.clone(), move |line| ov_bar.set_caption(line)))
    } else {
        None
    };
    let _voice = if !cfg.once && cfg.use_voice {
        let (vtx, vrx) = mpsc::channel::<VoiceEvent>();
        let tx_voice = steer_tx.clone();
        let ov_v = ov.clone();
        let spk_v = spk.clone();
        std::thread::Builder::new()
            .name("clappy-voice-bridge".into())
            .spawn(move || {
                let mut attention = Attention::default();
                while let Ok(ev) = vrx.recv() {
                    match ev {
                        VoiceEvent::Ready => eprintln!("[voice] listening for \"Clippy, ...\""),
                        VoiceEvent::Final(f) => {
                            let said = attention.hear(&f, Instant::now());
                            if said == Said::NotToMe {
                                continue;
                            }
                            if let Some(s) = &spk_v {
                                s.stop();
                            }
                            let Said::Command(c) = said else {
                                ov_v.set_caption("Listening");
                                continue;
                            };
                            eprintln!("[heard] {c}");
                            ov_v.set_caption(&c);
                            if tx_voice.send(c).is_err() {
                                break;
                            }
                        }
                        VoiceEvent::Error(e) => {
                            eprintln!("[voice] error: {e}");
                            ov_v.set_caption(format!("Not listening: {e}"));
                            break;
                        }
                    }
                }
            })
            .ok();
        Some(VoiceListener::start(vtx))
    } else {
        None
    };
    if !cfg.once {
        let tx_stdin = steer_tx;
        std::thread::Builder::new()
            .name("clappy-stdin".into())
            .spawn(move || {
                let stdin = io::stdin();
                for line in lines_of(stdin.lock()) {
                    if tx_stdin.send(line).is_err() {
                        break;
                    }
                }
            })
            .ok();
    }

    if let Some(prompt) = &cfg.initial_prompt {
        let mut sink = |_ev: TaskEvent| {};
        let last_hwnd = _composer
            .as_ref()
            .map_or(0, FloatingComposer::last_target_hwnd);
        execute_task_events(
            &cfg,
            &mut session,
            &mut stream,
            &watcher,
            &tk,
            &ov,
            spk.as_ref(),
            prompt,
            Some(&steer_rx),
            last_hwnd,
            true,
            &mut sink,
        )?;
        if cfg.once {
            if let Some(s) = &spk {
                let wait_end = Instant::now() + Duration::from_secs(6);
                while s.is_speaking() && Instant::now() < wait_end {
                    std::thread::sleep(Duration::from_millis(40));
                }
            }
            // What it drew goes with the program: leave time to see it.
            if matches!(
                draw::parse(prompt),
                Some(
                    draw::Ask::Mark { .. }
                        | draw::Ask::Draw { paint: false, .. }
                        | draw::Ask::Text { .. }
                        | draw::Ask::Callout { .. }
                        | draw::Ask::Workflow { .. }
                )
            ) {
                std::thread::sleep(Duration::from_secs(8));
            }
            // A camera view this command opened stays up until its window is closed.
            crate::camera::wait_closed();
            return Ok(());
        }
    }

    if cfg.once {
        return Err("--once requires an initial prompt".into());
    }

    let mut stdout = io::stdout();
    let mut need_prompt = true;
    loop {
        if tk.wants_quit() {
            break;
        }
        if need_prompt {
            print!("clippy-clappy> ");
            let _ = stdout.flush();
            need_prompt = false;
        }
        let line = match steer_rx.recv_timeout(Duration::from_millis(250)) {
            Ok(l) => l,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        need_prompt = true;
        let cmd = line.trim();
        if cmd.is_empty() {
            continue;
        }
        if cmd.eq_ignore_ascii_case("quit") || cmd.eq_ignore_ascii_case("exit") {
            break;
        }
        if cmd.eq_ignore_ascii_case("resume") {
            tk.resume();
            ov.set_status(StatusMode::Listening, session.label());
            continue;
        }
        if cmd.eq_ignore_ascii_case("clear") {
            ov.clear();
            continue;
        }
        // "stop" with nothing running: hush the voice, do not hand "stop" to the model as a task.
        if reflex::is_stop(cmd) {
            if let Some(sp) = spk.as_ref() {
                sp.stop();
            }
            ov.set_status(StatusMode::Listening, session.label());
            continue;
        }
        if tk.is_paused() {
            tk.resume();
        }
        let mut sink = |ev: TaskEvent| {
            if !cfg.dry_run {
                note_history(cmd, &ev);
            }
        };
        let last_hwnd = _composer
            .as_ref()
            .map_or(0, FloatingComposer::last_target_hwnd);
        if let Err(e) = execute_task_events(
            &cfg,
            &mut session,
            &mut stream,
            &watcher,
            &tk,
            &ov,
            spk.as_ref(),
            cmd,
            Some(&steer_rx),
            last_hwnd,
            true,
            &mut sink,
        ) {
            eprintln!("[error] {e}");
            ov.set_status(StatusMode::Listening, session.label());
        }
    }

    Ok(())
}

/// The lines of a stream, to its end. A line that is not UTF-8 (a console on another code page)
/// is read as well as it can be: it does not end the ones after it.
pub fn lines_of(mut from: impl BufRead) -> impl Iterator<Item = String> {
    std::iter::from_fn(move || {
        let mut line = Vec::new();
        match from.read_until(b'\n', &mut line) {
            Ok(n) if n > 0 => Some(String::from_utf8_lossy(&line).trim_end_matches(['\r', '\n']).to_string()),
            _ => None,
        }
    })
}

/// What came of a command, for the history on this PC.
pub fn note_history(asked: &str, ev: &TaskEvent) {
    match ev {
        TaskEvent::Action { text, tier, .. } | TaskEvent::Reply { text, tier, .. } => crate::history::note(asked, tier, text),
        TaskEvent::Blocked(why) => crate::history::note(asked, "blocked", why),
        TaskEvent::Status(_) | TaskEvent::Token(_) => {}
    }
}

fn max_settle(speed: Speed) -> Duration {
    match speed {
        Speed::Fastest => Duration::from_millis(160),
        Speed::Default => Duration::from_millis(240),
        Speed::Deliberate => Duration::from_millis(340),
    }
}

fn capture_turn_frame(
    stream: &mut ScreenStream,
    watcher: &ActivityWatcher,
    hybrid_grounding: bool,
    extra_private: &[String],
) -> Result<(TurnFrame, u128, u128, usize), String> {
    let monitor_rect = stream.monitor().rect;
    let extra = extra_private.to_vec();

    let ground_handle = if hybrid_grounding {
        Some(std::thread::spawn(move || {
            let _com = crate::capture::ComMtaGuard::enter();
            let tg = Instant::now();
            let text = ground::compact_grounding_summary(monitor_rect, &extra);
            (text, tg.elapsed().as_millis())
        }))
    } else {
        None
    };

    let tc = Instant::now();
    let frame = match stream.next_frame(true)? {
        FramePoll::Frame(f) => f,
        FramePoll::Unchanged => return Err("failed to grab screen frame".into()),
    };
    let cap_ms = tc.elapsed().as_millis();
    let masked = frame.private_masked;

    let (grounding_text, ground_ms) = match ground_handle {
        Some(h) => match h.join() {
            Ok((t, ms)) => (Some(t), ms),
            Err(_) => (None, 0),
        },
        None => (None, 0),
    };

    Ok((
        TurnFrame {
            jpeg: frame.jpeg,
            width: frame.width,
            height: frame.height,
            grounding_text,
            activity_log: watcher.summary(),
        },
        cap_ms,
        ground_ms,
        masked,
    ))
}

/// Upgrade any predicted coordinate click in `tc` using:
/// 1) Magnetic UIA Snap (~2 ms) onto exact interactive Windows control centers;
/// 2) 2x Native-Res Zoom-In Crop refinement when explicitly enabled (`--zoom-refine`) OR on
///    stuck/recovery turns (`force_zoom`).
fn refine_tool_call_precision(
    cfg: &RunConfig,
    session: &dyn VisionModelSession,
    stream: &ScreenStream,
    tc: &ToolCall,
    monitor: Rect,
    fallback_hint: &str,
    force_zoom: bool,
) -> ToolCall {
    if tc.name != "run_actions" {
        return tc.clone();
    }
    let Some(arr) = tc.args["actions"].as_array() else {
        return tc.clone();
    };
    let mut new_acts = Vec::with_capacity(arr.len());
    for item in arr {
        let mut a = item.clone();
        let kind = a["kind"].as_str().unwrap_or("");
        let is_click = matches!(kind, "click" | "double_click" | "right_click");
        let norm = a["normalized"].as_bool().unwrap_or(true);
        if is_click
            && let (Some(x), Some(y)) = (a["x"].as_i64(), a["y"].as_i64())
        {
            let hint = a["hint"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(fallback_hint)
                .to_string();
            let (px, py) = actions::resolve_point(x as i32, y as i32, norm, monitor);

            // 1. Magnetic UIA Snap (~2 ms)
            let mut snapped = false;
            if cfg.magnetic_snap
                && let Some((sx, sy, label)) =
                    ground::magnetic_snap(px, py, &hint, monitor, &cfg.extra_private)
            {
                let dist = ((sx - px).abs() + (sy - py).abs()) as usize;
                if dist <= 64 {
                    a["x"] = json!(sx);
                    a["y"] = json!(sy);
                    a["normalized"] = json!(false);
                    snapped = true;
                    eprintln!(
                        "[snap] ({px},{py}) -> ({sx},{sy}) {:?}",
                        if label.is_empty() { "uia-control" } else { &label }
                    );
                }
            }

            // 2. Coarse-to-fine 2x Zoom-In Crop Refinement when opted-in OR recovering from a miss
            if !snapped
                && (cfg.zoom_refine || force_zoom)
                && !hint.is_empty()
                && let Ok((crop_jpeg, crop_rect)) = stream.crop_around(px, py, 560)
                && let Some((cx_norm, cy_norm, ref_ms)) = session.refine_click_crop(&crop_jpeg, &hint)
            {
                let (rx, ry) = actions::resolve_point(cx_norm, cy_norm, true, crop_rect);
                eprintln!(
                    "[zoom-refine {ref_ms}ms] ({px},{py}) -> ({rx},{ry}) in {}x{} native crop",
                    crop_rect.w(),
                    crop_rect.h()
                );
                a["x"] = json!(rx);
                a["y"] = json!(ry);
                a["normalized"] = json!(false);
            }
        }
        new_acts.push(a);
    }

    let mut out = tc.clone();
    out.args["actions"] = Value::Array(new_acts);
    out
}

/// More than a small model should be trusted with: a long sentence, or many steps in one.
fn is_hard(prompt: &str) -> bool {
    let low = reflex::strip_conversational_wrappers(prompt).to_lowercase();
    let steps = [" and ", " then ", ", ", "; "].iter().map(|w| low.matches(w).count()).sum::<usize>();
    low.split_whitespace().count() >= 16 || steps >= 3
}

/// A question about something other than what is on the screen or the PC.
fn is_question(prompt: &str) -> bool {
    prompt.split_whitespace().count() >= 3 && asks_to_know(prompt) && reflex::classify_intent(prompt) == Intent::Chat
}

/// The local model found no way, and did nothing yet: another may.
fn another_may(why: &str) -> bool {
    why == crate::local_server::NO_MODEL || ["Couldn't do ", "Can't do that here", "Can't see ", "Not sure "].iter().any(|w| why.starts_with(w))
}

/// Carry out one command. With `--ask-claude`, Claude takes the hard ones and the questions from
/// the start, and any other the local model could not begin on.
#[allow(clippy::too_many_arguments)]
pub fn execute_task_events(
    cfg: &RunConfig,
    session: &mut dyn VisionModelSession,
    stream: &mut ScreenStream,
    watcher: &ActivityWatcher,
    tk: &TakeoverHandle,
    ov: &OverlayHandle,
    speaker: Option<&SpeakerHandle>,
    prompt: &str,
    steer_rx: Option<&mpsc::Receiver<String>>,
    last_external_hwnd: isize,
    echo_stdout: bool,
    on_event: &mut dyn FnMut(TaskEvent),
) -> Result<(), String> {
    let _task = tk.task();
    // Words for the overview agent are the host's to pass on (`rpc.rs`): here there is nobody to
    // give them to, and carried out as a command they would be something else.
    if cfg.inspect_hwnd.is_none() && cfg.windows.is_empty() && crate::overview::addressed(prompt).is_some() {
        let why = crate::overview::NO_LINK.to_string();
        ov.set_caption(&why);
        on_event(TaskEvent::Blocked(why.clone()));
        return Err(why);
    }
    if !cfg.ask_claude || cfg.backend == BackendKind::ClaudeCode || providers::claude_cli::program().is_none() {
        return run_task(
            cfg, session, stream, watcher, tk, ov, speaker, prompt, steer_rx, last_external_hwnd, echo_stdout, on_event,
        );
    }
    // Kept from command to command: started anew each time it would take twice as long to answer.
    thread_local! {
        static KEPT: std::cell::RefCell<Option<ClaudeCliSession>> = const { std::cell::RefCell::new(None) };
    }
    struct Keep(Option<ClaudeCliSession>);
    impl Drop for Keep {
        fn drop(&mut self) {
            if let Some(mut c) = self.0.take() {
                c.rest();
                KEPT.with(|k| *k.borrow_mut() = Some(c));
            }
        }
    }
    let mut keep = Keep(Some(KEPT.with(|k| k.borrow_mut().take()).unwrap_or_else(|| ClaudeCliSession::new(cfg.escalate_model.as_deref()))));
    let Some(claude) = keep.0.as_mut() else { return Err("Claude is not there".into()) };
    let mut held: Option<String> = None;
    let mut acted = false;
    // When a specialist Clippy Clappy RL model is active (`uses_short_prompt`), let it handle even
    // long form/multi-step prompts locally first — mid-flight `SessionBrain` subsidy rescues any
    // hard turn cleanly with far fewer cloud calls and lower latency. Only world questions bypass.
    let bypass_to_claude = is_question(prompt) || (is_hard(prompt) && !session.uses_short_prompt());
    if !bypass_to_claude {
        let mut listen = |ev: TaskEvent| match ev {
            TaskEvent::Blocked(why) if !acted && another_may(&why) => held = Some(why),
            ev => {
                acted |= matches!(ev, TaskEvent::Action { .. });
                on_event(ev);
            }
        };
        let came = run_task(
            cfg, session, stream, watcher, tk, ov, speaker, prompt, steer_rx, last_external_hwnd, echo_stdout, &mut listen,
        );
        match &came {
            Err(why) if !acted && another_may(why) && !tk.is_paused() && !tk.is_killed() => held = Some(why.clone()),
            _ => return came,
        }
        on_event(TaskEvent::Status("Asking Claude".into()));
        ov.set_status(StatusMode::Acting, "Asking Claude");
    } else if matches!(reflex::plan(prompt), Ok(None)) {
        claude.warm();
    }
    let came = run_task(
        cfg, claude, stream, watcher, tk, ov, speaker, prompt, steer_rx, last_external_hwnd, echo_stdout, on_event,
    );
    match (came, held) {
        // Claude could not be asked (offline, signed out, out of use): what the PC itself said stands.
        (Err(e), Some(why)) if e.starts_with("Claude") => {
            eprintln!("[claude] {e}");
            ov.set_caption(&why);
            on_event(TaskEvent::Blocked(why.clone()));
            Err(why)
        }
        (Err(e), None) if e.starts_with("Claude") => {
            eprintln!("[claude] {e}");
            run_task(
                cfg, session, stream, watcher, tk, ov, speaker, prompt, steer_rx, last_external_hwnd, echo_stdout, on_event,
            )
        }
        (came, _) => came,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_task(
    cfg: &RunConfig,
    session: &mut dyn VisionModelSession,
    stream: &mut ScreenStream,
    watcher: &ActivityWatcher,
    tk: &TakeoverHandle,
    ov: &OverlayHandle,
    speaker: Option<&SpeakerHandle>,
    prompt: &str,
    steer_rx: Option<&mpsc::Receiver<String>>,
    last_external_hwnd: isize,
    echo_stdout: bool,
    on_event: &mut dyn FnMut(TaskEvent),
) -> Result<(), String> {
    let monitor_rect = stream.monitor().rect;
    let as_said = prompt.trim();

    // "draw a cat", "circle the save button": looked up and drawn, never a click.
    if cfg.use_reflexes
        && crate::camera::parse(prompt).is_none()
        && let Some(ask) = draw::parse(prompt)
    {
        let t0 = Instant::now();
        ov.set_status(StatusMode::Acting, "Drawing");
        let res = run_draw(cfg, ask, session, stream, ov, on_event);
        ov.set_status(StatusMode::Listening, session.label());
        let ms = t0.elapsed().as_millis();
        return match res {
            Ok(text) => {
                ov.set_caption(&text);
                if echo_stdout {
                    println!("[draw {ms}ms] {text}");
                }
                if let Some(sp) = speaker {
                    sp.speak(&text);
                }
                on_event(TaskEvent::Action { text, ms, tier: "draw" });
                Ok(())
            }
            Err(why) => {
                ov.set_caption(&why);
                on_event(TaskEvent::Blocked(why.clone()));
                Err(why)
            }
        };
    }

    // "find the doc that has X in it": answered from Windows Search, no model, no screen.
    if cfg.use_reflexes
        && let Some(res) = answer_file_search(prompt, cfg.dry_run)
    {
        ov.set_status(StatusMode::Listening, session.label());
        return match res {
            Ok((shown, said, ms)) => {
                ov.set_caption(&said);
                if echo_stdout {
                    println!("[files {ms}ms] {shown}");
                }
                if let Some(sp) = speaker {
                    sp.speak(&said);
                }
                on_event(TaskEvent::Reply {
                    text: shown,
                    ms,
                    tier: "files",
                });
                Ok(())
            }
            Err(why) => {
                ov.set_caption(&why);
                on_event(TaskEvent::Blocked(why.clone()));
                Err(why)
            }
        };
    }

    // The camera view: show it, draw on it, play a round, answer what it shows.
    if cfg.use_reflexes
        && let Some(cmd) = crate::camera::parse(prompt)
    {
        ov.set_status(StatusMode::Acting, "Camera");
        let t0 = Instant::now();
        let res = run_camera(cmd, session, speaker, tk);
        ov.set_status(StatusMode::Listening, session.label());
        return match res {
            Ok(text) => {
                let ms = t0.elapsed().as_millis();
                ov.set_caption(&text);
                if echo_stdout {
                    println!("[camera {ms}ms] {text}");
                }
                if let Some(sp) = speaker {
                    sp.speak(&text);
                }
                on_event(TaskEvent::Reply {
                    text,
                    ms,
                    tier: "camera",
                });
                Ok(())
            }
            Err(why) => {
                ov.set_caption(&why);
                on_event(TaskEvent::Blocked(why.clone()));
                Err(why)
            }
        };
    }

    // The clock knows, a model makes it up ("It's 3:17 PM", at 21:42).
    if cfg.use_reflexes
        && let Some(text) = reflex::clock_answer(prompt)
    {
        ov.set_status(StatusMode::Listening, session.label());
        ov.set_caption(&text);
        if echo_stdout {
            println!("[clock] {text}");
        }
        if let Some(sp) = speaker {
            sp.speak(&text);
        }
        on_event(TaskEvent::Reply { text, ms: 0, tier: "clock" });
        return Ok(());
    }

    // 0. Conversational & Active-Agent Inspection Fast-Paths
    let mut intent = reflex::classify_intent(prompt);
    // No rule knows the sentence. A model that plans says whether it asks for something.
    let mut guessed = false;
    if intent == Intent::Chat && cfg.use_reflexes && prompt.split_whitespace().count() > 1 && !is_question(prompt) {
        wait_for_model(session, on_event)?;
        if session.plans() && planner::wants_doing(prompt, session) {
            intent = Intent::Action;
            guessed = true;
        }
    }
    match intent {
        Intent::InspectActive => {
            ov.set_status(StatusMode::Acting, "Reading window");
            let snap = crate::agent_inspect::inspect_window(
                cfg.inspect_hwnd,
                last_external_hwnd,
                &cfg.extra_private,
            )?;
            let who = snap
                .detected_agent
                .as_deref()
                .unwrap_or(snap.title.as_str());
            on_event(TaskEvent::Status(format!(
                "Inspecting {} ({}, {}ms)",
                who, snap.source, snap.extract_ms
            )));
            wait_for_model(session, on_event)?;
            let (reply, llm_ms, tier) = if snap.source != "title-only" {
                let mut on_tok = |chunk: &str| {
                    if echo_stdout {
                        print!("{chunk}");
                        let _ = io::stdout().flush();
                    }
                    on_event(TaskEvent::Token(chunk.to_string()));
                };
                match session.tldr_reply(&snap.to_tldr_prompt(prompt), &mut on_tok) {
                    Ok((r, ms)) => {
                        if echo_stdout {
                            println!();
                        }
                        (r, ms, "inspect")
                    }
                    Err(_) => {
                        let fb = crate::agent_inspect::heuristic_tldr(&snap);
                        if echo_stdout {
                            println!("{fb}");
                        }
                        (fb, 0, "inspect-instant")
                    }
                }
            } else {
                // Window had no UIA or OCR text: fall back to a 1-frame visual summary.
                let (f, cap_ms, _, _) =
                    capture_turn_frame(stream, watcher, false, &cfg.extra_private)?;
                let mut on_tok = |chunk: &str| {
                    if echo_stdout {
                        print!("{chunk}");
                        let _ = io::stdout().flush();
                    }
                    on_event(TaskEvent::Token(chunk.to_string()));
                };
                let (r, ms) = session.chat_reply(prompt, Some(&f), &mut on_tok)?;
                if echo_stdout {
                    println!();
                }
                (r, ms + cap_ms, "vision-tldr")
            };
            ov.set_status(StatusMode::Listening, session.label());
            ov.set_caption(&reply);
            if let Some(sp) = speaker {
                sp.speak(&reply);
            }
            on_event(TaskEvent::Reply {
                text: reply,
                ms: snap.extract_ms + llm_ms,
                tier,
            });
            return Ok(());
        }
        Intent::Chat => {
            ov.set_status(StatusMode::Acting, "Replying");
            wait_for_model(session, on_event)?;
            let mut on_tok = |chunk: &str| {
                if echo_stdout {
                    print!("{chunk}");
                    let _ = io::stdout().flush();
                }
                on_event(TaskEvent::Token(chunk.to_string()));
            };
            let (reply, ms) = session.chat_reply(prompt, None, &mut on_tok)?;
            if echo_stdout {
                println!();
            }
            ov.set_status(StatusMode::Listening, session.label());
            ov.set_caption(&reply);
            if let Some(sp) = speaker {
                sp.speak(&reply);
            }
            on_event(TaskEvent::Reply {
                text: reply,
                ms,
                tier: "chat",
            });
            return Ok(());
        }
        Intent::VisualQuestion => {
            ov.set_status(StatusMode::Acting, "Looking");
            session.prepare();
            let (f, cap_ms, _, masked_n) =
                capture_turn_frame(stream, watcher, false, &cfg.extra_private)?;
            if masked_n > 0 {
                on_event(TaskEvent::Status(format!(
                    "Masked {masked_n} private window(s)"
                )));
            }
            let mut on_tok = |chunk: &str| {
                if echo_stdout {
                    print!("{chunk}");
                    let _ = io::stdout().flush();
                }
                on_event(TaskEvent::Token(chunk.to_string()));
            };
            // The frame is the whole monitor scaled down: small text in it is a blur, and a small
            // model then "reads" some other window. Hand it the front window's actual text too.
            let ask = match crate::agent_inspect::inspect_window(
                cfg.inspect_hwnd,
                last_external_hwnd,
                &cfg.extra_private,
            ) {
                Ok(snap) if !snap.text.trim().is_empty() => {
                    let text = snap.text.trim();
                    let shown: String = if text.chars().count() > 800 {
                        let head: String = text.chars().take(380).collect();
                        let tail_rev: String = text.chars().rev().take(380).collect();
                        let tail: String = tail_rev.chars().rev().collect();
                        format!("{head}\n[...]\n{tail}")
                    } else {
                        text.to_string()
                    };
                    format!(
                        "{prompt}\n\nThe window in front is \"{}\". Text read from it:\n---\n{shown}\n---",
                        snap.title
                    )
                }
                _ => prompt.to_string(),
            };
            if !session.loaded() {
                eprintln!("[model] loading");
            }
            session.ensure()?;
            let (reply, ms) = session.chat_reply(&ask, Some(&f), &mut on_tok)?;
            if echo_stdout {
                println!();
            }
            ov.set_status(StatusMode::Listening, session.label());
            ov.set_caption(&reply);
            if let Some(sp) = speaker {
                sp.speak(&reply);
            }
            on_event(TaskEvent::Reply {
                text: reply,
                ms: ms + cap_ms,
                tier: "vision-chat",
            });
            return Ok(());
        }
        Intent::Action => {}
    }

    // A definite answer instead of an action ("Chrome is not installed") goes straight back.
    let idle_label = session.label().to_string();
    let say = |why: String, on_event: &mut dyn FnMut(TaskEvent)| -> String {
        ov.set_status(StatusMode::Listening, idle_label.as_str());
        ov.set_caption(&why);
        if let Some(sp) = speaker {
            sp.speak(&why);
        }
        on_event(TaskEvent::Blocked(why.clone()));
        why
    };
    // 1a. Commands that name controls of the window in front ("type alice in the name field",
    // "check remember me", "open the file menu and click print"): settled against the real
    // controls, no model. What they leave over carries on below as the task.
    let mut rest_of_task: Option<String> = None;
    if cfg.use_reflexes {
        let t0 = Instant::now();
        let mut hooks = ReflexHooks {
            overlay: ov.clone(),
        };
        let out = wincmd::run(
            prompt,
            &mut wincmd::Exec {
                monitor: monitor_rect,
                scale: stream.monitor().scale,
                speed: cfg.speed,
                takeover: tk,
                extra_private: &cfg.extra_private,
                dry_run: cfg.dry_run,
                hooks: &mut hooks,
            },
        );
        if !out.done.is_empty() {
            let ms = t0.elapsed().as_millis();
            let summary = out.summary();
            ov.set_status(StatusMode::Listening, session.label());
            ov.set_caption(&summary);
            if echo_stdout {
                println!("[window {ms}ms] {summary}");
            }
            if let Some(sp) = speaker {
                sp.speak(&summary);
            }
            on_event(TaskEvent::Action {
                text: summary.clone(),
                ms,
                tier: "window",
            });
            if cfg.record_rl && !cfg.dry_run {
                rl::record_step(prompt, 1, "window", &json!(summary), true, true, ms, None, false);
            }
        }
        match out.failed {
            // A missing control on the first step: the older tiers may still find a way.
            Some(wincmd::Fail::Missing(_)) if out.done.is_empty() => {}
            Some(fail) => return Err(say(fail.text().to_string(), on_event)),
            None if out.done.is_empty() => {}
            None => match out.rest {
                Some(rest) => rest_of_task = Some(rest),
                None => return Ok(()),
            },
        }
    }
    let prompt: &str = rest_of_task.as_deref().unwrap_or(prompt);
    // "turn on bluetooth", and the window in front has no such switch: Windows' own page does.
    let in_settings = if cfg.use_reflexes { reflex::settings_task(prompt) } else { None };
    let prompt: &str = in_settings.as_deref().unwrap_or(prompt);

    let reflex_plan = if cfg.use_reflexes {
        match reflex::plan(prompt) {
            // "type alice in the phone field" with no such field: not letters to type out.
            Ok(Some(p))
                if wincmd::names_a_field(prompt)
                    && p.actions.iter().any(|a| matches!(a, actions::Action::Type { .. })) =>
            {
                None
            }
            Ok(p) => p,
            Err(why) => return Err(say(why, on_event)),
        }
    } else {
        None
    };
    if let Some(plan) = reflex_plan {
        let t0 = Instant::now();
        ov.set_status(StatusMode::Acting, &plan.summary);
        let mut hooks = ReflexHooks {
            overlay: ov.clone(),
        };
        let out = actions::run_batch(
            &plan.actions,
            monitor_rect,
            cfg.speed,
            tk,
            &cfg.extra_private,
            cfg.dry_run,
            &mut hooks,
        );
        ov.set_status(StatusMode::Listening, session.label());
        if let Some(err) = out.stopped {
            on_event(TaskEvent::Blocked(err.clone()));
            return Err(err);
        }
        let ms = t0.elapsed().as_millis();
        ov.set_caption(&plan.summary);
        if echo_stdout {
            println!("[reflex {ms}ms] {}", plan.summary);
        }
        if let Some(sp) = speaker {
            sp.speak(&plan.summary);
        }
        on_event(TaskEvent::Action {
            text: plan.summary.clone(),
            ms,
            tier: "reflex",
        });
        if cfg.record_rl && !cfg.dry_run {
            rl::record_step(prompt, 1, "reflex", &json!(plan.summary), true, true, ms, None, false);
        }
        return Ok(());
    }

    // 1b. Tier-0 Direct UIA Click (~25 ms, zero LLM tokens!): e.g. "click Settings" / "click New tab".
    if cfg.use_reflexes
        && let Some(target_text) = reflex::try_direct_click_target(prompt)
    {
        let t0 = Instant::now();
        let act = vec![actions::Action::ClickText {
            window: None,
            text: target_text.clone(),
            count: 1,
        }];
        let mut hooks = ReflexHooks {
            overlay: ov.clone(),
        };
        let out = actions::run_batch(
            &act,
            monitor_rect,
            cfg.speed,
            tk,
            &cfg.extra_private,
            cfg.dry_run,
            &mut hooks,
        );
        if out.stopped.is_none() {
            let ms = t0.elapsed().as_millis();
            let msg = out
                .log
                .first()
                .cloned()
                .unwrap_or_else(|| format!("Clicked {target_text:?}"));
            ov.set_status(StatusMode::Listening, session.label());
            ov.set_caption(&msg);
            if echo_stdout {
                println!("[uia-reflex {ms}ms] {msg}");
            }
            if let Some(sp) = speaker {
                sp.speak(&format!("Clicked {target_text}"));
            }
            on_event(TaskEvent::Action {
                text: msg,
                ms,
                tier: "uia-reflex",
            });
            return Ok(());
        }
    }

    // 1b'. "open X" that is no app, folder or site, with nothing on the screen called that: said,
    // and nothing is pressed. A model sent to look for it clicks something else ("open hedge"
    // pressed a picture of a penguin).
    let one_step = !reflex::several_steps(&prompt.to_ascii_lowercase());
    let aimed = reflex::aimed_at(prompt);
    let named = rest_of_task.is_none().then(|| reflex::open_request(prompt)).flatten().filter(|r| r.strong);
    if cfg.use_reflexes
        && one_step
        && let (Some(req), Some(what)) = (&named, &aimed)
        && !by_its_look(what)
        && marks::find(&req.name, false, monitor_rect, &cfg.extra_private).is_empty()
    {
        return Err(say(format!("Can't find \"{}\"", req.name), on_event));
    }

    // What is left needs the model: it loads while an app is opened and the window is read.
    session.prepare();

    // 1c. Smart Pre-Launch Prefix: e.g. "Open Settings and check Windows Update" or "Open YouTube and ..."
    // launches in ~15 ms BEFORE Turn 1 so the model starts right inside the target app/site!
    let mut active_prompt = prompt.to_string();
    let mut did_prelaunch = false;
    let prefix = if cfg.use_reflexes {
        match reflex::extract_launch_prefix(prompt) {
            Ok(p) => p,
            Err(why) => return Err(say(why, on_event)),
        }
    } else {
        None
    };
    if let Some((pre_plan, remaining_task)) = prefix {
        let t0 = Instant::now();
        ov.set_status(StatusMode::Acting, &pre_plan.summary);
        let mut hooks = ReflexHooks {
            overlay: ov.clone(),
        };
        let out = actions::run_batch(
            &pre_plan.actions,
            monitor_rect,
            cfg.speed,
            tk,
            &cfg.extra_private,
            cfg.dry_run,
            &mut hooks,
        );
        // The launch is step 1. Once it went through the model continues inside the app, even
        // if a slow cold start outlasted the wait: asking it to "open X" again would open two.
        if out.completed >= 1 {
            eprintln!(
                "[pre-launch {}ms] {} -> handing off to model",
                t0.elapsed().as_millis(),
                pre_plan.summary
            );
            active_prompt = remaining_task;
            did_prelaunch = true;
            stream.wait_until_settled(Duration::from_millis(220));
        } else if let Some(why) = out.stopped {
            // Nothing opened (not installed, private app, refused): say so instead of
            // sending the model to hunt for an app that is not there.
            return Err(say(why, on_event));
        }
    }

    // 1d'. The planner: the task worked out over the window's controls, when the model can plan.
    // Try 0-ms compiled UIA playbook replay first (when enabled) so repeated desktop tasks finish
    // in ~50 ms without waking or calling any model.
    let look_only = !cfg.hybrid_grounding || !cfg.use_reflexes || is_about_looks(&active_prompt);
    let mut planner_fell_back = false;
    macro_rules! plan_here {
        () => {
            if !look_only {
                if cfg.use_playbooks
                    && cfg.windows.is_empty()
                    && !cfg.dry_run
                    && let Some(res) = try_replay_uia_playbook(cfg, &active_prompt, monitor_rect, tk, ov, steer_rx, echo_stdout, on_event)
                {
                    match res {
                        Ok(said) => {
                            ov.set_status(StatusMode::Listening, session.label());
                            ov.set_caption(&said);
                            if let Some(sp) = speaker {
                                sp.speak(&said);
                            }
                            return Ok(());
                        }
                        Err(why) => return Err(say(why, on_event)),
                    }
                }
                wait_for_model(session, on_event)?;
                match run_planner(cfg, &active_prompt, session, monitor_rect, tk, ov, steer_rx, echo_stdout, on_event) {
                    Some(Ok(said)) => {
                        ov.set_status(StatusMode::Listening, session.label());
                        ov.set_caption(&said);
                        if let Some(sp) = speaker {
                            sp.speak(&said);
                        }
                        return Ok(());
                    }
                    Some(Err(why)) => return Err(say(why, on_event)),
                    // It only might have been a task: never one to click about for.
                    None if guessed => return Err(say("Can't do that here".into(), on_event)),
                    None => {
                        planner_fell_back = true;
                    }
                }
            }
        };
    }

    // 1d. Tier-1 Instant Rust UIA Scorer (~25 ms) + Compact Top-6 `localdive` Router (~280 ms):
    // Only invokes the model when pre-scoring finds relevant candidates (0 ms overhead on visual/spatial tasks!).
    let lower_p = active_prompt.to_ascii_lowercase();
    let is_visual_or_multistep = did_prelaunch
        || !cfg.hybrid_grounding
        || lower_p.contains(" and ")
        || lower_p.contains(" then ")
        || [
            "annotate", "highlight", "draw", "circle", "drag", "top ", "bottom ", "left ",
            "right ", "corner", "middle", "center", "red ", "blue ", "green ", "yellow ", "icon",
            "first ", "second ", "third ", "video", "image", "picture",
        ]
        .iter()
        .any(|w| lower_p.contains(w));
    if is_visual_or_multistep {
        plan_here!();
    }
    if !is_visual_or_multistep
        && let Some(fg) = ground::resolve_window("foreground", &cfg.extra_private)
    {
        let tu = Instant::now();
        let elems = ground::read_uia_elements(fg.h(), monitor_rect, 28);
        let uia_ms = tu.elapsed().as_millis();
        let scored = rank_uia_candidates(&active_prompt, &elems);

        // Tier-1a: Unambiguous direct lexical UIA match -> ~25 ms, ZERO LLM tokens!
        let wants_type = lower_p.contains("search ") || lower_p.contains("type ") || lower_p.contains("enter ");
        if !wants_type
            && let Some(&(best_idx, best_score)) = scored.first()
            && best_score >= 80
            && scored.get(1).is_none_or(|&(_, s2)| best_score >= s2 + 25)
        {
            let el = &elems[best_idx];
            let act = vec![actions::Action::Click {
                x: el.px,
                y: el.py,
                button: "left".into(),
                count: 1,
                normalized: false,
            }];
            let mut hooks = ReflexHooks {
                overlay: ov.clone(),
            };
            let out = actions::run_batch(
                &act,
                monitor_rect,
                cfg.speed,
                tk,
                &cfg.extra_private,
                cfg.dry_run,
                &mut hooks,
            );
            ov.set_status(StatusMode::Listening, session.label());
            if let Some(why) = out.stopped {
                eprintln!("[uia-instant {uia_ms}ms] blocked: {why}");
                ov.set_caption(&why);
                return Err(why);
            }
            let summary = format!("Clicked {:?} ({})", el.name, el.kind);
            ov.set_caption(&summary);
            if echo_stdout {
                println!("[uia-instant {uia_ms}ms] {summary}");
            }
            if let Some(sp) = speaker {
                sp.speak(&format!("Clicked {}", el.name));
            }
            on_event(TaskEvent::Action {
                text: summary,
                ms: uia_ms,
                tier: "uia-instant",
            });
            return Ok(());
        }

        plan_here!();

        // Tier-1b: Compact Top-6 `localdive` single-pass router (~250-400 ms, ~50 tokens!).
        if !scored.is_empty() {
            wait_for_model(session, on_event)?;
            let top: Vec<ground::UiElement> = scored
                .iter()
                .take(6)
                .map(|&(idx, _)| elems[idx].clone())
                .collect();
            if let Some((pick, pick_ms)) = session.pick_uia_action(&active_prompt, &fg.title, &top) {
                match pick {
                    UiaPick::Click(idx) => {
                        let el = &top[idx];
                        let act = vec![actions::Action::Click {
                            x: el.px,
                            y: el.py,
                            button: "left".into(),
                            count: 1,
                            normalized: false,
                        }];
                        let mut hooks = ReflexHooks {
                            overlay: ov.clone(),
                        };
                        let out = actions::run_batch(
                            &act,
                            monitor_rect,
                            cfg.speed,
                            tk,
                            &cfg.extra_private,
                            cfg.dry_run,
                            &mut hooks,
                        );
                        ov.set_status(StatusMode::Listening, session.label());
                        if let Some(why) = out.stopped {
                            eprintln!("[uia-fast uia={uia_ms}ms model={pick_ms}ms] blocked: {why}");
                            ov.set_caption(&why);
                            return Err(why);
                        }
                        let summary = format!("Clicked {:?} ({})", el.name, el.kind);
                        ov.set_caption(&summary);
                        if echo_stdout {
                            println!("[uia-fast uia={uia_ms}ms model={pick_ms}ms] {summary}");
                        }
                        if let Some(sp) = speaker {
                            sp.speak(&format!("Clicked {}", el.name));
                        }
                        on_event(TaskEvent::Action {
                            text: summary,
                            ms: uia_ms + pick_ms,
                            tier: "uia-fast",
                        });
                        return Ok(());
                    }
                    UiaPick::ClickAndType(idx, text) => {
                        let el = &top[idx];
                        let mut act = vec![
                            actions::Action::Click {
                                x: el.px,
                                y: el.py,
                                button: "left".into(),
                                count: 1,
                                normalized: false,
                            },
                            actions::Action::Type { text: text.clone() },
                        ];
                        // Enter submits a form: only when the words ask for a search or a send.
                        if ["search", "look up", "find ", "go to", "submit", "send", "press enter", "hit enter"]
                            .iter()
                            .any(|w| lower_p.contains(w))
                        {
                            act.push(actions::Action::Keys {
                                combo: "enter".into(),
                            });
                        }
                        let mut hooks = ReflexHooks {
                            overlay: ov.clone(),
                        };
                        let out = actions::run_batch(
                            &act,
                            monitor_rect,
                            cfg.speed,
                            tk,
                            &cfg.extra_private,
                            cfg.dry_run,
                            &mut hooks,
                        );
                        ov.set_status(StatusMode::Listening, session.label());
                        if let Some(why) = out.stopped {
                            eprintln!("[uia-fast uia={uia_ms}ms model={pick_ms}ms] blocked: {why}");
                            ov.set_caption(&why);
                            return Err(why);
                        }
                        let summary = format!("Typed {text:?} into {:?}", el.name);
                        ov.set_caption(&summary);
                        if echo_stdout {
                            println!("[uia-fast uia={uia_ms}ms model={pick_ms}ms] {summary}");
                        }
                        if let Some(sp) = speaker {
                            sp.speak(&format!("Typed {text}"));
                        }
                        on_event(TaskEvent::Action {
                            text: summary,
                            ms: uia_ms + pick_ms,
                            tier: "uia-fast",
                        });
                        return Ok(());
                    }
                    UiaPick::NeedVision => {
                        eprintln!("[uia-fast uia={uia_ms}ms model={pick_ms}ms] -> escalating to vision");
                    }
                }
            }
        }
    }

    wait_for_model(session, on_event)?;
    let mut pending_user: Option<&str> = Some(&active_prompt);
    let mut pending_results: Vec<ToolResultMsg> = Vec::new();
    let mut need_frame = true;
    // When the UIA planner fell through (sparse/unlabeled window) and the task is not purely
    // visual, start Turn 1 with numbered SoM badges so the vision model locks on immediately.
    let mut use_som_this_turn = planner_fell_back && cfg.hybrid_grounding && !is_about_looks(&active_prompt);
    let mut last_action_sig = String::new();
    let mut last_raw_sig = String::new();
    let mut last_step_ok = false;
    let mut last_step_changed = false;
    let mut raw_repeats = 0u8;
    let is_multi_step = [" then ", " and ", ", "].iter().any(|w| lower_p.contains(w));
    let mut typed_place = Place::default();
    let mut typed_log: Vec<(Place, String)> = Vec::new();
    let mut repeat_count = 0u8;
    let mut recorded_steps: Vec<String> = Vec::new();
    let mut saw_private_screen = false;
    let mut announced_privacy = false;
    let mut consecutive_refusals = 0u8;
    let _ = watcher.take_saw_private();

    if cfg.use_playbooks
        && let Some(hint) = playbook::find_hint(prompt)
    {
        eprintln!("[playbook] matched local memory");
        session.push_feedback(&hint);
    }

    // A command of one step is held to what is really there (`Gate`).
    let gate = Gate::of(&active_prompt, aimed.filter(|_| !did_prelaunch), one_step && !did_prelaunch);
    if let Gate::Thing(what) = &gate {
        ov.set_status(StatusMode::Acting, "Looking");
        if let FramePoll::Frame(f) = stream.next_frame(true)?
            && let Some(p) = session.yes(&f.jpeg, &format!("Is this on the screen: {what}? Answer yes or no."))
        {
            eprintln!("[gate] {what:?} on the screen: {p:.2}");
            if p < 0.5 {
                return Err(say(format!("Can't see \"{what}\" on the screen"), on_event));
            }
        }
    }
    let mut clicked_once = false;
    // Something was done to the PC in this task.
    let mut acted = false;

    for step_idx in 1..=cfg.max_steps {
        // Non-blocking mid-task user steering (OpenDive pattern): type anytime while running!
        if let Some(rx) = steer_rx {
            while let Ok(steer) = rx.try_recv() {
                let s = steer.trim();
                if s.is_empty() {
                    continue;
                }
                if reflex::is_stop(s) {
                    ov.set_status(StatusMode::Listening, session.label());
                    return Err("stopped by user".into());
                }
                if s.eq_ignore_ascii_case("quit") || s.eq_ignore_ascii_case("exit") {
                    tk.quit();
                    return Err("stopped by user".into());
                }
                eprintln!("[steer] applying live note: {s}");
                session.push_feedback(&format!("Live user steering instruction: {s}"));
            }
        }
        if tk.is_killed() {
            return Err("stopped by user (double-Esc)".into());
        }
        if tk.is_paused() {
            return Err(format!(
                "paused by user takeover ({})",
                tk.reason().unwrap_or_default()
            ));
        }

        ov.set_status(StatusMode::Acting, format!("Step {step_idx}"));
        let (frame_opt, cap_ms, ground_ms) = if need_frame {
            // Skip slow UIA+OCR grounding thread on normal GUI-Owl visual turns (saves ~140 ms/turn!).
            let need_ground_thread = cfg.hybrid_grounding && !session.requires_frame();
            let (mut f, c, g, masked_n) =
                capture_turn_frame(stream, watcher, need_ground_thread, &cfg.extra_private)?;
            if masked_n > 0 {
                saw_private_screen = true;
                if !announced_privacy {
                    eprintln!(
                        "[privacy] masked {masked_n} private window(s) (input on private apps is blocked)"
                    );
                    announced_privacy = true;
                }
            }
            // Adaptive Stuck-Turn Set-of-Mark (SoM): burn up to 12 compact badges ONLY when stuck!
            if use_som_this_turn {
                if let Some(fg) = ground::resolve_window("foreground", &cfg.extra_private) {
                    let elems = ground::read_uia_elements(fg.h(), monitor_rect, 12);
                    if !elems.is_empty()
                        && let Ok((som_jpeg, legend)) = stream.som_jpeg_for(&elems)
                    {
                        f.jpeg = som_jpeg;
                        f.grounding_text = Some(legend);
                        eprintln!("[som] overlaid {} numbered recovery targets", elems.len());
                    }
                }
                use_som_this_turn = false;
            }
            (Some(f), c, g)
        } else {
            (None, 0, 0)
        };

        let mut streamed_any = false;
        let mut cap_buf = String::new();
        let mut on_tok = |chunk: &str| {
            if echo_stdout {
                print!("{chunk}");
                let _ = io::stdout().flush();
            }
            streamed_any = true;
            cap_buf.push_str(chunk);
            if cap_buf.len() >= 12 {
                let tail: String = cap_buf
                    .chars()
                    .rev()
                    .take(68)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect();
                ov.set_caption(tail.replace('\n', " "));
            }
        };

        let turn = session.step(
            pending_user.take(),
            frame_opt.as_ref(),
            &pending_results,
            &mut on_tok,
        )?;
        pending_results.clear();
        if streamed_any && echo_stdout {
            println!();
        }

        eprintln!(
            "[step {step_idx}] capture={cap_ms}ms ground={ground_ms}ms model={}ms tools={}",
            turn.latency_ms,
            turn.tool_calls.len()
        );

        // A graphics chip that takes this long over a picture gets smaller ones from here on.
        if turn.latency_ms > SLOW_LOOK_MS && stream.max_edge() > SMALL_FRAME {
            eprintln!("[frame] {} ms a look: {SMALL_FRAME} px pictures from here on", turn.latency_ms);
            stream.set_max_edge(SMALL_FRAME);
        }

        if turn.tool_calls.is_empty() {
            let reply_clean = crate::voice::clean_for_speech(&turn.text);
            if reply_clean.is_empty() && !acted {
                return Err(say(format!("Couldn't do \"{as_said}\""), on_event));
            }
            if !reply_clean.is_empty() {
                if let Some(sp) = speaker {
                    sp.speak(&reply_clean);
                }
                on_event(TaskEvent::Reply {
                    text: reply_clean,
                    ms: turn.latency_ms + cap_ms,
                    tier: "vision",
                });
            }
            ov.set_status(StatusMode::Listening, session.label());
            return Ok(());
        }

        // A small local model often does a step and then asks for the very same step again
        // instead of saying it is done ("hello world" got typed five times). Typing and
        // opening are never meant twice in a row: the repeat is the model's "done".
        let raw_sig: String = turn
            .tool_calls
            .iter()
            .map(|tc| format!("{}:{};", tc.name, tc.args))
            .collect();
        if last_step_ok
            && raw_sig == last_raw_sig
            && let Some(summary) = once_only_summary(&turn.tool_calls)
        {
            eprintln!("[step {step_idx}] same step asked twice -> done");
            if echo_stdout {
                println!("[done] {summary}");
            }
            if let Some(sp) = speaker {
                sp.speak(&summary);
            }
            on_event(TaskEvent::Reply {
                text: summary,
                ms: turn.latency_ms,
                tier: "done",
            });
            ov.set_status(StatusMode::Listening, session.label());
            return Ok(());
        }
        // The same goes for a click that worked: asked for again at the same spot, with nothing
        // in the task about doing it more than once, it would press Save eight times over.
        raw_repeats = if raw_sig == last_raw_sig { raw_repeats + 1 } else { 0 };
        if last_step_ok
            && raw_repeats >= 1
            && clicks_only(&turn.tool_calls)
            && !wants_repeats(&active_prompt)
            && let label = clicked_label(&turn.tool_calls, monitor_rect)
            // Proof the first click was the one meant: the screen answered it, or it sits on
            // a control the task names. Without proof, or in a task with more steps to come,
            // one retry and then stop.
            && (raw_repeats >= 2
                || (!is_multi_step
                    && (last_step_changed
                        || label
                            .as_deref()
                            .is_some_and(|l| crate::controls::name_score(l, &active_prompt) >= 70))))
        {
            let summary = match label {
                Some(l) if !l.is_empty() && l.len() <= 60 => format!("Clicked {l}"),
                _ => "Clicked".to_string(),
            };
            eprintln!("[step {step_idx}] same click asked again -> done");
            if echo_stdout {
                println!("[done] {summary}");
            }
            on_event(TaskEvent::Reply {
                text: summary,
                ms: turn.latency_ms,
                tier: "done",
            });
            ov.set_status(StatusMode::Listening, session.label());
            return Ok(());
        }
        last_raw_sig = raw_sig;

        // The same loop with a click in between (click, type, click, type ...) left
        // "hello worldhello worldhello world": text already typed at this place in this task
        // is not typed again, the task is done.
        let mut place_after = typed_place.clone();
        let typing = typing_steps(&turn.tool_calls, &mut place_after);
        if let Some((_, text)) = typing
            .iter()
            .find(|(p, t)| typed_log.iter().any(|(lp, lt)| lt == t && lp.same_as(p)))
        {
            let summary = format!("Typed {text:?}");
            eprintln!("[step {step_idx}] text already typed here -> done");
            if echo_stdout {
                println!("[done] {summary}");
            }
            if let Some(sp) = speaker {
                sp.speak(&summary);
            }
            on_event(TaskEvent::Reply {
                text: summary,
                ms: turn.latency_ms,
                tier: "done",
            });
            ov.set_status(StatusMode::Listening, session.label());
            return Ok(());
        }

        let mut mutated = false;
        let mut finished = false;
        let mut step_refusal: Option<String> = None;
        let mut sig_this_step = String::new();

        let recovery_turn = cfg.zoom_refine && repeat_count >= 1;
        for tc in &turn.tool_calls {
            let refined = refine_tool_call_precision(
                cfg,
                &*session,
                stream,
                tc,
                monitor_rect,
                &active_prompt,
                recovery_turn,
            );
            // Before a click the model looks at the very spot: only a yes presses it.
            if let Some((x, y)) = click_point(&refined, monitor_rect)
                && let Some(ask) = gate.question()
                && let Ok(spot) = stream.ringed(x, y)
                && let Some(p) = session.yes(&spot, &ask)
            {
                eprintln!("[gate] ({x},{y}): {p:.2}");
                if p < gate.sure() {
                    ov.set_status(StatusMode::Listening, session.label());
                    if clicked_once {
                        return Ok(()); // the step asked for is done; the model was wandering on
                    }
                    let why = match &gate {
                        Gate::Thing(what) => format!("Not sure which one is \"{what}\""),
                        _ => format!("Not sure how to do \"{}\"", active_prompt.trim()),
                    };
                    return Err(say(why, on_event));
                }
                clicked_once = true;
            }
            sig_this_step.push_str(&refined.name);
            sig_this_step.push(':');
            sig_this_step.push_str(&refined.args.to_string());

            let out = execute_tool(
                &refined.name,
                &refined.args,
                monitor_rect,
                cfg.speed,
                tk,
                ov,
                &cfg.extra_private,
                cfg.dry_run,
            );
            for line in format_tool_outcome_lines(&out.result, cfg.dry_run) {
                eprintln!("{line}");
                if let Some(rest) = line.strip_prefix("[blocked] ") {
                    on_event(TaskEvent::Blocked(rest.to_string()));
                } else if let Some(rest) = line.strip_prefix("[action] ").or_else(|| line.strip_prefix("[dry-run] ")) {
                    on_event(TaskEvent::Action {
                        text: rest.to_string(),
                        ms: turn.latency_ms + cap_ms,
                        tier: "vision",
                    });
                }
            }
            if cfg.record_rl && !cfg.dry_run {
                rl::record_step(
                    prompt,
                    step_idx,
                    "vision",
                    &refined.args,
                    out.result["ok"].as_bool().unwrap_or(false),
                    out.mutated_screen,
                    turn.latency_ms,
                    frame_opt.as_ref().map(|f| f.jpeg.as_slice()),
                    saw_private_screen,
                );
            }
            if let Some(why) = out.result["stopped"].as_str() {
                ov.set_caption(why);
                if why.to_ascii_lowercase().contains("private") {
                    saw_private_screen = true;
                }
                if why.starts_with("refused:") {
                    step_refusal = Some(why.to_string());
                }
            } else if let Some(err) = out.result["error"].as_str() {
                ov.set_caption(err);
            }
            if out.mutated_screen {
                mutated = true;
            }
            acted |= out.result["completed"].as_u64().is_some_and(|n| n > 0) || refined.name == "annotate";
            if out.finished {
                // "Open Netflix", says a small model, and calls it done without a single step.
                if !acted && !asks_to_know(as_said) {
                    return Err(say(format!("Couldn't do \"{as_said}\""), on_event));
                }
                finished = true;
                if let Some(sum) = out.final_summary {
                    if echo_stdout {
                        println!("[done] {sum}");
                    }
                    if let Some(sp) = speaker {
                        sp.speak(&sum);
                    }
                    on_event(TaskEvent::Reply {
                        text: sum,
                        ms: turn.latency_ms,
                        tier: "done",
                    });
                }
            }
            pending_results.push(ToolResultMsg {
                id: refined.id.clone(),
                name: refined.name.clone(),
                output: out.result,
            });
            if tk.is_killed() || tk.is_paused() {
                break;
            }
        }
        last_step_ok = pending_results
            .iter()
            .all(|r| r.output["ok"].as_bool() != Some(false));
        if last_step_ok && !cfg.dry_run {
            typed_place = place_after;
            typed_log.extend(typing);
        }

        if let Some(hint_line) = turn.text.lines().next() {
            let clean = hint_line.trim().trim_start_matches("Action:").trim();
            if !clean.is_empty() && recorded_steps.len() < 12 {
                recorded_steps.push(clean.chars().take(72).collect());
            }
        }

        if finished {
            if watcher.take_saw_private() {
                saw_private_screen = true;
            }
            if cfg.use_playbooks && !cfg.dry_run && !saw_private_screen && !recorded_steps.is_empty() {
                playbook::record_success(prompt, &recorded_steps);
            }
            ov.set_status(StatusMode::Listening, session.label());
            return Ok(());
        }

        if cfg.dry_run {
            eprintln!("[dry-run] planned action shown (re-run without --dry-run to execute)");
            ov.set_status(StatusMode::Listening, session.label());
            return Ok(());
        }

        if let Some(refusal) = step_refusal {
            consecutive_refusals = consecutive_refusals.saturating_add(1);
            if consecutive_refusals >= 3 {
                ov.set_status(StatusMode::Listening, session.label());
                return Err(format!("blocked 3 times ({refusal})"));
            }
        } else {
            consecutive_refusals = 0;
        }

        if sig_this_step == last_action_sig && !sig_this_step.is_empty() {
            repeat_count += 1;
        } else {
            last_action_sig = sig_this_step;
            repeat_count = 0;
        }

        last_step_changed = false;
        if mutated {
            let saw_change = stream.wait_until_settled(max_settle(cfg.speed));
            last_step_changed = saw_change;
            if repeat_count >= 1 {
                use_som_this_turn = true;
                session.push_feedback(
                    "You repeated the same action. Pick a different target badge, type text if a field is focused, or press a shortcut.",
                );
            } else if !saw_change {
                session.push_feedback(
                    "If an input or address bar is now focused, type text or press Enter instead of clicking it again.",
                );
            }
            need_frame = true;
        } else {
            need_frame = session.requires_frame();
        }
    }

    ov.set_status(StatusMode::Listening, session.label());
    Err(format!("reached max steps ({})", cfg.max_steps))
}

/// The task is after an answer, so ending it with words alone is no empty claim.
fn asks_to_know(task: &str) -> bool {
    const ASKS: &[&str] = &[
        "what", "what's", "whats", "who", "when", "where", "why", "how", "which", "is", "are", "does", "did", "do", "check", "tell",
        "read", "find", "see", "count", "look", "describe", "summarize", "explain", "compare", "make sure",
    ];
    let low = reflex::strip_conversational_wrappers(task).to_lowercase();
    low.split_whitespace().next().is_some_and(|w| ASKS.contains(&w)) || task.trim_end().ends_with('?')
}

/// Words that say what a thing looks like or where it is: only a look finds it.
fn by_its_look(what: &str) -> bool {
    const LOOK: &[&str] = &[
        "red", "blue", "green", "yellow", "orange", "purple", "pink", "black", "white", "grey", "gray", "brown", "icon", "picture",
        "image", "photo", "logo", "arrow", "circle", "square", "round", "left", "right", "top", "bottom", "middle", "center", "corner",
        "first", "second", "third", "last", "next", "previous", "big", "small", "under", "above", "below", "beside", "this", "that", "it",
        "one", "video", "result", "link", "button", "menu", "tab", "file", "email", "message", "page",
    ];
    what.to_lowercase().split(|c: char| !c.is_alphanumeric()).any(|w| LOOK.contains(&w))
}

/// Said by how it looks or where it is, which a list of controls does not tell: "the red one in
/// the corner", "drag the box to the left".
fn is_about_looks(task: &str) -> bool {
    const LOOK: &[&str] = &[
        "corner", "icon", "logo", "drag", "draw", "circle", "highlight", "annotate", "picture of", "photo of", "image of", "pixel",
        "on the left", "on the right", "at the top", "at the bottom", "in the middle", "under the", "next to the", "above the", "below the",
    ];
    let low = task.to_lowercase();
    LOOK.iter().any(|w| low.contains(w))
}

struct SessionBrain<'a> {
    primary: &'a mut dyn VisionModelSession,
    escalate: Option<Box<dyn VisionModelSession>>,
    /// Consecutive/repeated local failures in the current window part: 1st rescue hands back to
    /// the fast local model; 2nd failure in the same part lets the stronger model finish that part.
    local_failures: u8,
    taken_over: bool,
    subsidy_calls: u32,
    short_prompt: bool,
    recorded: Option<Vec<rl::PlannerTurnRecord>>,
    subsidy_pairs: Vec<rl::PlannerTurnRecord>,
}

impl planner::Brain for SessionBrain<'_> {
    fn can_say(&self) -> bool {
        true
    }

    fn short_prompt(&self) -> bool {
        self.short_prompt
    }

    fn reset_part(&mut self) {
        self.local_failures = 0;
        self.taken_over = false;
    }

    fn says_yes(&mut self, messages: &[(&str, &str)]) -> Option<bool> {
        if self.taken_over
            && let Some(ans) = self.escalate_says_yes(messages)
        {
            return Some(ans);
        }
        let said = self
            .primary
            .plan_in(messages, r#"root ::= "yes" | "no""#, PlanSlot::Check)?
            .ok()?;
        Some(said.trim().eq_ignore_ascii_case("yes"))
    }

    fn escalate_says_yes(&mut self, messages: &[(&str, &str)]) -> Option<bool> {
        let said = self
            .escalate
            .as_ref()?
            .plan_in(messages, r#"root ::= "yes" | "no""#, PlanSlot::Check)?
            .ok()?;
        self.subsidy_calls += 1;
        Some(said.trim().eq_ignore_ascii_case("yes"))
    }

    fn split(&mut self, messages: &[(&str, &str)], grammar: &str) -> Option<String> {
        self.primary.plan_in(messages, grammar, PlanSlot::Split)?.ok()
    }

    fn escalate_split(&mut self, messages: &[(&str, &str)], grammar: &str) -> Option<String> {
        let said = self.escalate.as_ref()?.plan_in(messages, grammar, PlanSlot::Split)?.ok()?;
        self.subsidy_calls += 1;
        Some(said)
    }

    fn answer(&mut self, messages: &[(&str, &str)]) -> Result<String, String> {
        if self.taken_over
            && let Some(Ok(said)) = self.escalate.as_ref().and_then(|e| e.plan_in(messages, planner::GRAMMAR, PlanSlot::Main))
        {
            self.subsidy_calls += 1;
            return Ok(said);
        }
        self.primary
            .plan_in(messages, planner::GRAMMAR, PlanSlot::Main)
            .unwrap_or_else(|| Err("this model does not plan".into()))
    }

    fn escalate(&mut self, messages: &[(&str, &str)]) -> Option<Result<String, String>> {
        let said = self.escalate.as_ref()?.plan_in(messages, planner::GRAMMAR, PlanSlot::Main);
        if matches!(said, Some(Ok(_))) {
            self.subsidy_calls += 1;
            self.local_failures = self.local_failures.saturating_add(1);
            // Subsidize-then-hand-back: 1st rescue fixes the hard turn and returns control to the
            // fast local RL model; 2nd failure in the same part hands the rest of that part over.
            if self.local_failures >= 2 {
                self.taken_over = true;
            }
        }
        said
    }

    fn on_turn(&mut self, kind: &str, prompt: &str, answer: &str, latency_ms: u128) {
        if let Some(log) = &mut self.recorded {
            log.push(rl::PlannerTurnRecord {
                kind: kind.to_string(),
                prompt: prompt.to_string(),
                answer: answer.to_string(),
                local_attempt: None,
                latency_ms,
            });
        }
    }

    fn on_subsidy(
        &mut self,
        kind: &str,
        prompt: &str,
        local_attempt: &str,
        subsidy_answer: &str,
        latency_ms: u128,
    ) {
        let rec = rl::PlannerTurnRecord {
            kind: kind.to_string(),
            prompt: prompt.to_string(),
            answer: subsidy_answer.to_string(),
            local_attempt: Some(local_attempt.to_string()),
            latency_ms,
        };
        if let Some(log) = &mut self.recorded {
            log.push(rec.clone());
        }
        self.subsidy_pairs.push(rec);
    }
}

/// Try 0-model compiled UIA playbook replay for a repeated non-destructive task in the
/// foreground window. Returns `None` if no compiled playbook exists or the UI changed.
#[allow(clippy::too_many_arguments)]
fn try_replay_uia_playbook(
    cfg: &RunConfig,
    task: &str,
    monitor: Rect,
    tk: &TakeoverHandle,
    ov: &OverlayHandle,
    steer_rx: Option<&mpsc::Receiver<String>>,
    echo_stdout: bool,
    on_event: &mut dyn FnMut(TaskEvent),
) -> Option<Result<String, String>> {
    let fg = ground::resolve_window("foreground", &cfg.extra_private)?;
    let compiled = playbook::find_uia(&fg.title, task)?;
    if let Err(why) = capture::ensure_desktop_ready() {
        return Some(Err(why));
    }
    let t0 = Instant::now();
    let mut steer = || heard_meanwhile(steer_rx, tk);
    let mut hooks = ReflexHooks { overlay: ov.clone() };
    let mut hands = |h: planner::Hand| -> Result<(), String> {
        let act = match h {
            planner::Hand::Click { x, y, count } => {
                actions::Action::Click { x, y, button: "left".into(), count, normalized: false }
            }
            planner::Hand::Type(text) => actions::Action::Type { text },
            planner::Hand::Keys(combo) => actions::Action::Keys { combo: combo.into() },
        };
        let out = actions::run_batch(&[act], monitor, cfg.speed, tk, &cfg.extra_private, cfg.dry_run, &mut hooks);
        tk.arm_hands_off();
        out.stopped.map_or(Ok(()), Err)
    };
    let mut desk = planner::WinDesk::new(&[], tk, &cfg.extra_private, false, Some(&mut hands), &mut steer);
    tk.arm_hands_off();
    ov.set_status(StatusMode::Acting, "Replaying");
    let res = planner::replay_compiled(task, &compiled, &mut desk, &mut |line| {
        ov.set_status(StatusMode::Acting, line);
        on_event(TaskEvent::Status(sentence(line)));
    });
    tk.set_armed(false);
    match res {
        Ok(Some(done)) => {
            let ms = t0.elapsed().as_millis();
            let said = done.iter().map(|d| sentence(d)).collect::<Vec<_>>().join(". ");
            let said = if said.is_empty() { "Done".into() } else { said };
            if echo_stdout {
                println!("[playbook {ms}ms] {said}");
            }
            on_event(TaskEvent::Action { text: said.clone(), ms, tier: "playbook" });
            Some(Ok(said))
        }
        Ok(None) => None,
        Err(why) => {
            if why.contains(planner::LEFT_OFF) {
                // Not the same way again: the next time it is worked out anew.
                playbook::forget_uia(&fg.title, task);
            }
            Some(Err(why))
        }
    }
}

/// What was said to the task while it runs: a note for it, or `Err` when it is to stop.
fn heard_meanwhile(steer_rx: Option<&mpsc::Receiver<String>>, tk: &TakeoverHandle) -> Result<Option<String>, String> {
    let mut more = Vec::new();
    for line in steer_rx.into_iter().flat_map(|rx| rx.try_iter()) {
        match line.trim() {
            "" => {}
            s if reflex::is_stop(s) => return Err("stopped by user".into()),
            s if ["quit", "exit"].iter().any(|w| s.eq_ignore_ascii_case(w)) => {
                tk.quit();
                return Err("stopped by user".into());
            }
            s => more.push(s.to_string()),
        }
    }
    Ok((!more.is_empty()).then(|| more.join(". ")))
}

/// The task over the window's controls. `None`: not one for it (the model does not plan, the
/// window says nothing about itself, or nothing in it fits and a picture may show more).
#[allow(clippy::too_many_arguments)]
fn run_planner(
    cfg: &RunConfig,
    task: &str,
    session: &mut dyn VisionModelSession,
    monitor: Rect,
    tk: &TakeoverHandle,
    ov: &OverlayHandle,
    steer_rx: Option<&mpsc::Receiver<String>>,
    echo_stdout: bool,
    on_event: &mut dyn FnMut(TaskEvent),
) -> Option<Result<String, String>> {
    if !session.plans() {
        return None;
    }
    let t0 = Instant::now();
    let mut steer = || heard_meanwhile(steer_rx, tk);
    let mut hooks = ReflexHooks { overlay: ov.clone() };
    let mut hands = |h: planner::Hand| -> Result<(), String> {
        let act = match h {
            planner::Hand::Click { x, y, count } => {
                actions::Action::Click { x, y, button: "left".into(), count, normalized: false }
            }
            planner::Hand::Type(text) => actions::Action::Type { text },
            planner::Hand::Keys(combo) => actions::Action::Keys { combo: combo.into() },
        };
        let out = actions::run_batch(&[act], monitor, cfg.speed, tk, &cfg.extra_private, cfg.dry_run, &mut hooks);
        tk.arm_hands_off();
        out.stopped.map_or(Ok(()), Err)
    };
    let background = !cfg.windows.is_empty();
    let mut desk = planner::WinDesk::new(
        &cfg.windows,
        tk,
        &cfg.extra_private,
        cfg.dry_run,
        if background { None } else { Some(&mut hands) },
        &mut steer,
    );
    // Its own steps leave the pointer alone, so moving it is no takeover. A click or a key is: the
    // window in front, which the steps go to, may be another one after it.
    if !background {
        if let Err(why) = capture::ensure_desktop_ready() {
            return Some(Err(why));
        }
        tk.arm_hands_off();
    }
    ov.set_status(StatusMode::Acting, "Working");
    let escalate_sess = match providers::resolve_escalation_backend(cfg) {
        Ok(Some(resolved)) => match providers::open_http_session(&resolved, cfg.local_only) {
            Ok(s) if s.plans() => Some(s),
            Ok(_) => None,
            Err(e) => {
                eprintln!("[escalate] skipped: {e}");
                None
            }
        },
        Ok(None) if cfg.ask_claude && cfg.backend != BackendKind::ClaudeCode && providers::claude_cli::program().is_some() => {
            Some(Box::new(ClaudeCliSession::new(cfg.escalate_model.as_deref())) as Box<dyn VisionModelSession>)
        }
        Ok(None) => None,
        Err(e) => {
            eprintln!("[escalate] blocked: {e}");
            None
        }
    };
    let short_prompt = cfg.short_prompt || session.uses_short_prompt();
    let model_label = session.label().to_string();
    let mut brain = SessionBrain {
        primary: session,
        escalate: escalate_sess,
        local_failures: 0,
        taken_over: false,
        subsidy_calls: 0,
        short_prompt,
        recorded: (cfg.record_rl && !cfg.dry_run).then(Vec::new),
        subsidy_pairs: Vec::new(),
    };
    let mut first_ms = None;
    let start_window = if background {
        None
    } else {
        ground::resolve_window("foreground", &cfg.extra_private).map(|w| w.title)
    };
    let out = planner::run(task, &mut desk, &mut brain, &mut |line| {
        first_ms.get_or_insert(t0.elapsed().as_millis());
        ov.set_status(StatusMode::Acting, line);
        on_event(TaskEvent::Status(sentence(line)));
    });
    tk.set_armed(false);
    let ms = t0.elapsed().as_millis();
    if cfg.use_playbooks
        && !cfg.dry_run
        && !background
        && out.end == planner::End::Done
        && let Some(win_title) = &start_window
    {
        let compiled: Vec<playbook::CompiledStep> = out.executed.iter().filter_map(planner::Step::to_compiled).collect();
        if !compiled.is_empty() && compiled.len() == out.executed.len() {
            playbook::record_uia(win_title, task, &compiled);
        }
    }
    if let Some(turns) = brain.recorded.take() {
        let (outcome_kind, ok) = match &out.end {
            planner::End::Done => ("done", true),
            planner::End::Cant(_) => ("cant", false),
            planner::End::Stopped(_) => ("stopped", false),
        };
        rl::record_planner_episode(task, &model_label, &turns, &out.done, outcome_kind, ok, ms, false);
    } else if !cfg.dry_run && out.end == planner::End::Done && !brain.subsidy_pairs.is_empty() {
        rl::record_subsidy_pairs(task, &model_label, &brain.subsidy_pairs, false);
    }
    if brain.subsidy_calls > 0 {
        eprintln!("[subsidy] {} turns", brain.subsidy_calls);
    }
    eprintln!("[plan] {} steps, {} questions, first step {} ms, all {ms} ms", out.done.len(), out.turns, first_ms.unwrap_or(0));
    let said = out.done.iter().map(|d| sentence(d)).collect::<Vec<_>>().join(". ");
    match out.end {
        // A dry run presses nothing, so the window never moves on: what it would do first is the answer.
        planner::End::Cant(_) if cfg.dry_run && !out.done.is_empty() => {
            on_event(TaskEvent::Action { text: said.clone(), ms, tier: "plan" });
            Some(Ok(said))
        }
        planner::End::Done => {
            let said = if said.is_empty() { "Nothing to do: it is like that already".into() } else { said };
            if echo_stdout {
                println!("[plan {ms}ms] {said}");
            }
            on_event(TaskEvent::Action { text: said.clone(), ms, tier: "plan" });
            Some(Ok(said))
        }
        planner::End::Stopped(why) => Some(Err(if said.is_empty() { why } else { format!("{said}. {why}") })),
        // Nothing here fits: the picture may show what the controls don't say.
        planner::End::Cant(_) if out.done.is_empty() && !background => None,
        planner::End::Cant(need) if out.done.is_empty() => Some(Err(format!("Can't do that here: {need}"))),
        planner::End::Cant(need) => Some(Err(format!("{said}. Couldn't finish: {need}"))),
    }
}

fn sentence(s: &str) -> String {
    let mut c = s.chars();
    c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
}

/// One task in one window, wherever that window is and with the pointer left to its owner
/// (`--window`). When `--ask-claude` is set, uses local RL planning first with live Sonnet
/// intelligence subsidy on hard splits/stuck turns, and falls back to Claude if no local model fits.
fn run_in_window(cfg: &RunConfig, prompt: &str) -> Result<(), String> {
    let mut session = crate::providers::lazy::LazySession::new(cfg.clone());
    let takeover = TakeoverWatch::start()?;
    let _task = takeover.handle().task();
    let ov = OverlayHandle::disabled();
    let monitor = monitors().first().map(|m| m.rect).unwrap_or_default();
    if let Err(err) = session.ensure() {
        if cfg.ask_claude && cfg.backend != BackendKind::ClaudeCode && providers::claude_cli::program().is_some() {
            let mut claude = ClaudeCliSession::new(cfg.escalate_model.as_deref());
            return run_planner(cfg, prompt, &mut claude, monitor, &takeover.handle(), &ov, None, true, &mut |_| {})
                .unwrap_or_else(|| Err("Can't do that here".into()))
                .map(|_| ());
        }
        return Err(err);
    }
    if !session.plans() {
        if cfg.ask_claude && cfg.backend != BackendKind::ClaudeCode && providers::claude_cli::program().is_some() {
            let mut claude = ClaudeCliSession::new(cfg.escalate_model.as_deref());
            return run_planner(cfg, prompt, &mut claude, monitor, &takeover.handle(), &ov, None, true, &mut |_| {})
                .unwrap_or_else(|| Err("Can't do that here".into()))
                .map(|_| ());
        }
        return Err("--window needs a model that plans (e.g. Qwen4-35B-A3B, Qwen3.5, GUI-Owl-1.5-8B, Qwen3-VL-8B, or a cloud model)".into());
    }
    run_planner(cfg, prompt, &mut session, monitor, &takeover.handle(), &ov, None, true, &mut |_| {})
        .unwrap_or_else(|| Err("Can't do that here".into()))
        .map(|_| ())
}

/// What a click has to agree with. A small model asked to click always clicks: asked first
/// whether the thing is there, and then about the ringed spot, it stopped 50 of 52 wrong clicks
/// and none of 21 right ones, for a quarter of a second.
enum Gate {
    /// "click the red penguin": the thing itself.
    Thing(String),
    /// "turn on bluetooth": what the click has to lead to.
    Goal(String),
    /// Several steps, or words to type and drag: a click need not look like the whole of it.
    Open,
}

impl Gate {
    fn of(prompt: &str, aimed: Option<String>, one_step: bool) -> Gate {
        let low = reflex::strip_conversational_wrappers(prompt).to_ascii_lowercase();
        let by_hand = ["type ", "enter ", "write ", "search ", "find ", "look up ", "scroll", "drag ", "fill ", "swipe ", "hover ", "move "];
        if !one_step || by_hand.iter().any(|v| low.starts_with(v)) {
            return Gate::Open;
        }
        match aimed {
            Some(what) => Gate::Thing(what),
            None => Gate::Goal(prompt.trim().to_string()),
        }
    }

    fn question(&self) -> Option<String> {
        match self {
            Gate::Thing(what) => Some(format!("A red ring marks one spot. Is the thing in the ring this: {what}? Answer yes or no.")),
            Gate::Goal(goal) => Some(format!(
                "A red ring marks one spot. The user said: \"{goal}\". Is clicking the thing in the ring the way to do that? Answer yes or no."
            )),
            Gate::Open => None,
        }
    }

    fn sure(&self) -> f32 {
        match self {
            Gate::Goal(_) => 0.82,
            _ => 0.5,
        }
    }
}

/// Where a turn's first click goes, in screen pixels.
fn click_point(tc: &ToolCall, monitor: Rect) -> Option<(i32, i32)> {
    if tc.name != "run_actions" {
        return None;
    }
    tc.args["actions"].as_array()?.iter().find_map(|a| {
        if !matches!(a["kind"].as_str()?, "click" | "double_click" | "right_click") {
            return None;
        }
        let norm = a["normalized"].as_bool().unwrap_or(true);
        Some(actions::resolve_point(a["x"].as_i64()? as i32, a["y"].as_i64()? as i32, norm, monitor))
    })
}

#[cfg(test)]
mod claude_tests {
    use super::*;

    #[test]
    fn claude_gets_the_hard_ones_and_the_questions() {
        for hard in [
            "reply to nora that the boat is fine on saturday, then move her mail to travel and star it",
            "find the cheapest lamp, put two in the cart, use the code SAVE10 and go to the checkout",
        ] {
            assert!(is_hard(hard), "{hard}");
        }
        for easy in ["Clippy, open YouTube", "turn on large text and make it dark mode", "open notepad, type hello"] {
            assert!(!is_hard(easy), "{easy}");
        }
        assert!(is_question("why is the sky blue") && is_question("what's a good name for a cat?"));
        for no in ["good job", "open edge", "what's on my screen", "what is codex doing right now", "check remember me"] {
            assert!(!is_question(no), "{no}");
        }
        assert!(another_may(crate::local_server::NO_MODEL) && another_may("Couldn't do \"x\""));
        // a private window, a person at the mouse and an app that is not there are answers
        for no in ["refused: the window in front is private, click another one first", "paused: mouse moved", "Chrome is not installed"] {
            assert!(!another_may(no), "{no}");
        }
    }
}

/// A look at a new frame slower than this is a chip that can't take the bigger picture.
const SLOW_LOOK_MS: u128 = 2_200;
const SMALL_FRAME: u32 = 640;

/// How long a mark and a drawing stay up.
const MARK_FOR: Duration = Duration::from_secs(12);
const DRAWING_FOR: Duration = Duration::from_secs(20);

/// Wait for the model, saying so when it is not there yet.
fn wait_for_model(session: &mut dyn VisionModelSession, on_event: &mut dyn FnMut(TaskEvent)) -> Result<(), String> {
    if !session.loaded() {
        on_event(TaskEvent::Status("Starting model".into()));
    }
    session.ensure()
}

/// Will `prompt`, or what it is becoming, need the model? Asked while it is typed.
pub fn needs_model(prompt: &str) -> bool {
    let text = prompt.trim();
    // (words for the overview agent never go to the local model)
    if text.split_whitespace().count() < 2 || crate::overview::addressed(text).is_some() {
        return false;
    }
    if let Some(ask) = draw::parse(text) {
        return match ask {
            draw::Ask::Draw { subject, .. } => draw::scene(&subject).is_err() && !draw::half_typed(&subject),
            draw::Ask::Workflow { steps, .. } => steps.is_empty(),
            _ => false,
        };
    }
    // "draw me a", "circle the": a drawing whose thing is still to come
    let verb = text.split_whitespace().next().unwrap_or("").to_ascii_lowercase();
    if ["draw", "circle", "underline", "highlight", "arrow", "point"].contains(&verb.as_str()) {
        return false;
    }
    if crate::files::parse(text).is_some() || crate::camera::parse(text).is_some() || wincmd::plausible(text) {
        return false;
    }
    match reflex::classify_intent(text) {
        Intent::Action => {
            // an opening verb alone ("open th") is still becoming a command that needs none
            let opens = ["open ", "launch ", "start ", "close ", "quit ", "go to ", "search ", "scroll ", "press ", "play "];
            let low = text.to_ascii_lowercase();
            !opens.iter().any(|v| low.starts_with(v)) && matches!(reflex::plan(text), Ok(None))
        }
        _ => true,
    }
}

/// The monitor a command is about: where the pick is, else where the window in front is, else
/// the one asked for at the start.
pub fn monitor_for(cfg: &RunConfig) -> Option<Monitor> {
    let mons = monitors();
    let mid = |r: Rect| ((r.l + r.r) / 2, (r.t + r.b) / 2);
    let at = cfg
        .pick
        .or_else(|| ground::resolve_window("foreground", &cfg.extra_private).map(|w| w.rect))
        .map(mid);
    at.and_then(|(x, y)| mons.iter().find(|m| m.rect.contains(x, y)))
        .or_else(|| mons.get(cfg.monitor_index))
        .or_else(|| mons.first())
        .cloned()
}

/// Carry out a drawing request and return the line to tell the user.
fn run_draw(
    cfg: &RunConfig,
    ask: draw::Ask,
    session: &mut dyn VisionModelSession,
    stream: &mut ScreenStream,
    ov: &OverlayHandle,
    on_event: &mut dyn FnMut(TaskEvent),
) -> Result<String, String> {
    use draw::{Ask, Mark, Target};
    let screen = stream.monitor().rect;
    let scale = stream.monitor().scale as f32 / 100.0;
    let paint = matches!(ask, Ask::Draw { paint: true, .. });
    if !ov.draws() && !paint {
        return Err("Drawing on the screen is off (--no-overlay)".into());
    }
    match ask {
        Ask::Clear => {
            ov.clear();
            Ok("Cleared".into())
        }
        Ask::Draw { subject, paint } => {
            let scene = match draw::scene(&subject) {
                Ok(s) => s,
                Err(missing) => {
                    // Arbitrary subject: ask model for compact animated vector strokes first,
                    // falling back to emoji pictograms only if vector JSON wasn't returned.
                    wait_for_model(session, on_event)?;
                    let (vec_raw, _) = session.think(
                        "You are an instant vector sketcher. Output ONLY compact JSON: \
                         {\"strokes\":[{\"color\":\"cyan\",\"lines\":[[[x,y],[x2,y2],...]]}]} \
                         with coordinates 0..100 (x right, y down), 3 to 12 clean strokes that clearly depict the subject. No prose.",
                        &subject,
                        220,
                    )?;
                    eprintln!("[draw] custom vector for {missing:?}: {}", vec_raw.chars().take(120).collect::<String>());
                    if let Some(sc) = draw::scene_from_vector_json(&vec_raw) {
                        sc
                    } else {
                        let (said, _) = session.think(
                            "You pick emoji. Answer with 1 to 3 emoji that together picture what the user names. Emoji only, no words.",
                            &subject,
                            12,
                        )?;
                        draw::scene_of(&said).ok_or_else(|| format!("No picture for \"{subject}\""))?
                    }
                }
            };
            if paint {
                let path = scene.save(&subject)?;
                if !cfg.dry_run {
                    crate::capture::ensure_desktop_ready()?;
                    std::process::Command::new("mspaint.exe")
                        .arg(&path)
                        .spawn()
                        .map_err(|e| format!("Paint didn't open: {e}"))?;
                }
                return Ok(format!("Drew {} in Paint", draw::with_article(&subject)));
            }
            let (area, share) = match cfg.pick {
                Some(r) if r.w() >= 80 && r.h() >= 80 => (r, 0.85),
                _ => (screen, 0.42),
            };
            let (k, at) = scene.fit(area, share);
            ov.clear();
            ov.annotate(Shape::Drawing { scene: std::sync::Arc::new(scene), k, at }, DRAWING_FOR);
            Ok(format!("Drew {}", draw::with_article(&subject)))
        }
        Ask::Text { text, at, rgb, size } => {
            let rgb = rgb.unwrap_or((56, 189, 248));
            let (mx, my) = (screen.w(), screen.h());
            let (x, y) = match at {
                draw::ScreenSpot::Center => (screen.l + mx / 2, screen.t + my / 2),
                draw::ScreenSpot::Top => (screen.l + mx / 2, screen.t + (my as f32 * 0.14) as i32),
                draw::ScreenSpot::Bottom => (screen.l + mx / 2, screen.t + (my as f32 * 0.84) as i32),
                draw::ScreenSpot::TopLeft => (screen.l + (mx as f32 * 0.22) as i32, screen.t + (my as f32 * 0.16) as i32),
                draw::ScreenSpot::TopRight => (screen.l + (mx as f32 * 0.78) as i32, screen.t + (my as f32 * 0.16) as i32),
                draw::ScreenSpot::BottomLeft => (screen.l + (mx as f32 * 0.22) as i32, screen.t + (my as f32 * 0.82) as i32),
                draw::ScreenSpot::BottomRight => (screen.l + (mx as f32 * 0.78) as i32, screen.t + (my as f32 * 0.82) as i32),
            };
            ov.annotate(
                Shape::Text { text: text.clone(), x, y, size_px: size.px(), rgb, card: true },
                DRAWING_FOR,
            );
            Ok(format!("Put \"{text}\" on screen"))
        }
        Ask::Callout { target, text, number, rgb } => {
            let front = || ground::resolve_window("foreground", &cfg.extra_private).map(|w| w.rect.intersect(&screen));
            let anchor = match &target {
                Target::This => cfg.pick.or_else(front).ok_or_else(|| "Nothing is picked".to_string())?,
                Target::Named(name) => {
                    let found = marks::find(name, false, screen, &cfg.extra_private);
                    if let Some(first) = found.first() {
                        first.rect
                    } else {
                        point_with_model(cfg, name, session, stream, on_event)?.rect
                    }
                }
            };
            let from = marks::arrow_start(anchor, screen, scale);
            let rgb = rgb.unwrap_or((52, 211, 153));
            ov.annotate(
                Shape::Callout { anchor, from, text: text.clone(), number, rgb },
                DRAWING_FOR,
            );
            Ok(format!("Labelled with \"{text}\""))
        }
        Ask::Workflow { title, mut steps, target_page, rgb } => {
            let rgb = rgb.unwrap_or((56, 189, 248));
            if steps.is_empty()
                && let Some(goal) = &target_page
            {
                // Live page-aware workflow sketching: inspect foreground UIA controls (~15 ms),
                // then ask the warm model for 3-6 crisp workflow steps tailored to this screen.
                let ui_snap = ground::read_screen_ui(Some("foreground"), screen, 32, &cfg.extra_private);
                let win_title = ui_snap["window"].as_str().unwrap_or("Desktop");
                let ctrls: Vec<&str> = ui_snap["elements"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|e| e["name"].as_str()).take(24).collect())
                    .unwrap_or_default();
                wait_for_model(session, on_event)?;
                let user_q = format!(
                    "Active window: {win_title}\nVisible controls: {}\nWorkflow goal: {goal}",
                    ctrls.join(", ")
                );
                let (reply, _) = session.think(
                    "Output a crisp 3-to-6 step workflow as one line using ` -> ` arrows (e.g. `Open Settings -> Click Account -> Toggle Dark Mode -> Save`). Short action labels (2-5 words each), no prose.",
                    &user_q,
                    120,
                )?;
                steps = draw::parse_workflow_steps(&reply);
                if steps.is_empty() {
                    steps = vec![format!("Open {win_title}"), format!("Go to {goal}"), "Complete action".into()];
                }
            }
            ov.clear();
            // Position the workflow diagram cleanly on the lower-center band so live controls stay readable
            let area = Rect::new(
                screen.l + (screen.w() as f32 * 0.06) as i32,
                screen.t + (screen.h() as f32 * 0.52) as i32,
                screen.r - (screen.w() as f32 * 0.06) as i32,
                screen.b - (screen.h() as f32 * 0.08) as i32,
            );
            ov.annotate(
                Shape::Workflow { title: title.clone(), steps: steps.clone(), area, rgb },
                DRAWING_FOR,
            );
            // Also drop numbered Skydive step callouts onto any real UI controls matching the steps!
            let mut pinned = 0u32;
            for (idx, st) in steps.iter().enumerate().take(4) {
                let key = st
                    .split_whitespace()
                    .skip_while(|w| matches!(w.to_ascii_lowercase().as_str(), "click" | "press" | "open" | "go" | "to" | "select" | "toggle"))
                    .collect::<Vec<_>>()
                    .join(" ");
                if key.len() >= 3
                    && let Some(hit) = marks::find(&key, false, screen, &cfg.extra_private).into_iter().next()
                {
                    let from = marks::arrow_start(hit.rect, screen, scale);
                    ov.annotate(
                        Shape::Callout {
                            anchor: hit.rect,
                            from,
                            text: st.clone(),
                            number: Some(idx as u32 + 1),
                            rgb: (52, 211, 153),
                        },
                        DRAWING_FOR,
                    );
                    pinned += 1;
                }
            }
            let pin_note = if pinned > 0 { format!(" ({pinned} pinned on screen)") } else { String::new() };
            Ok(format!("Sketched {}-step workflow: {}{pin_note}", steps.len(), steps.join(" -> ")))
        }
        Ask::Mark { mark, on, from, every, rgb } => {
            let front = || ground::resolve_window("foreground", &cfg.extra_private).map(|w| w.rect.intersect(&screen));
            let mut find = |t: &Target, every: bool| -> Result<Vec<marks::Found>, String> {
                match t {
                    Target::This => cfg
                        .pick
                        .or_else(front)
                        .map(|rect| vec![marks::Found { rect, name: "it".into() }])
                        .ok_or_else(|| "Nothing is picked".to_string()),
                    Target::Named(name) => {
                        let found = marks::find(name, every, screen, &cfg.extra_private);
                        if !found.is_empty() {
                            return Ok(found);
                        }
                        point_with_model(cfg, name, session, stream, on_event).map(|f| vec![f])
                    }
                }
            };
            let found = find(&on, every)?;
            let start = match &from {
                Some(t) => find(t, false)?.first().map(|f| ((f.rect.l + f.rect.r) / 2, (f.rect.t + f.rect.b) / 2)),
                None => None,
            };
            let rgb = rgb.unwrap_or(if mark == Mark::Highlight { (250, 204, 21) } else { (239, 68, 68) });
            for f in &found {
                let from = (mark == Mark::Arrow).then(|| start.unwrap_or_else(|| marks::arrow_start(f.rect, screen, scale)));
                ov.annotate(Shape::Mark { mark, rect: f.rect, from, rgb }, MARK_FOR);
            }
            let did = match mark {
                Mark::Ring => "Circled",
                Mark::Box => "Boxed",
                Mark::Arrow => "Pointed at",
                Mark::Underline => "Underlined",
                Mark::Highlight => "Highlighted",
            };
            Ok(match found.as_slice() {
                [one] => format!("{did} {}", one.name.chars().take(60).collect::<String>()),
                many => format!("{did} {} places", many.len()),
            })
        }
    }
}

/// Nothing on the screen carries the name ("the red car", an icon with no label): the model
/// looks and points, then looks again at that spot in full detail.
fn point_with_model(
    cfg: &RunConfig,
    what: &str,
    session: &mut dyn VisionModelSession,
    stream: &mut ScreenStream,
    on_event: &mut dyn FnMut(TaskEvent),
) -> Result<marks::Found, String> {
    session.prepare();
    let screen = stream.monitor().rect;
    let FramePoll::Frame(f) = stream.next_frame(true)? else {
        return Err("failed to grab screen frame".into());
    };
    wait_for_model(session, on_event)?;
    let lost = || format!("Can't see \"{what}\"");
    if session.yes(&f.jpeg, &format!("Is this on the screen: {what}? Answer yes or no.")).is_some_and(|p| p < 0.5) {
        return Err(lost());
    }
    let (nx, ny, ms) = session.refine_click_crop(&f.jpeg, what).ok_or_else(lost)?;
    let (mut x, mut y) = actions::resolve_point(nx, ny, true, screen);
    let mut close_ms = 0;
    if let Ok((jpeg, crop)) = stream.crop_around(x, y, 560)
        && let Some((cx, cy, t)) = session.refine_click_crop(&jpeg, what)
    {
        (x, y) = actions::resolve_point(cx, cy, true, crop);
        close_ms = t;
    }
    eprintln!("[point] {what:?} -> ({x},{y}) in {ms} + {close_ms} ms");
    crate::privacy::PrivacyGuard::new(cfg.extra_private.clone())
        .check_point(x, y)
        .map_err(|_| "That window is private".to_string())?;
    let r = (30.0 * stream.monitor().scale as f32 / 100.0) as i32;
    let spot = Rect::new(x - r, y - r, x + r, y + r);
    // the control under it when it is one thing, not the page round it
    let rect = ground::control_box_at(x, y)
        .filter(|b| b.w() * 3 < screen.w() && b.h() * 4 < screen.h())
        .unwrap_or(spot);
    Ok(marks::Found { rect, name: what.to_string() })
}

/// When every action of a model turn is one that is never meant twice in a row (typing text,
/// opening an app), a short "what was done" line. `None` for turns that may repeat (clicks,
/// scrolls, key presses).
fn once_only_summary(calls: &[crate::tools::ToolCall]) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    for tc in calls {
        if tc.name != "run_actions" {
            return None;
        }
        for act in tc.args["actions"].as_array()? {
            let kind = act["kind"]
                .as_str()
                .or_else(|| act["action"].as_str())
                .or_else(|| act["type"].as_str())?;
            match kind {
                "type" | "type_text" => parts.push(format!("Typed {:?}", act["text"].as_str()?)),
                "open" | "open_app" | "launch" => parts.push(format!(
                    "Opened {}",
                    act["target"].as_str().or_else(|| act["app"].as_str())?
                )),
                _ => return None,
            }
        }
    }
    (!parts.is_empty()).then(|| parts.join(", "))
}

/// Answer a request for a file by its contents or name: (what to show, what to say, ms).
/// `None` when the prompt is not such a request. The best match is shown selected in its
/// folder, or opened when the request said "open" and it is a document.
fn answer_file_search(prompt: &str, dry_run: bool) -> Option<Result<(String, String, u128), String>> {
    let ask = crate::files::parse(prompt)?;
    // An installed app of that name wins: "open sticky notes" is the app, not a note.
    if ask.open && ask.name_only && matches!(reflex::plan(prompt), Ok(Some(_))) {
        return None;
    }
    let t0 = Instant::now();
    let found = match crate::files::search(&ask, 5) {
        Ok(f) => f,
        Err(why) => return Some(Err(why)),
    };
    let (mut shown, mut said) = crate::files::describe(&ask, &found);
    if let Some(top) = found.first()
        && !dry_run
        && crate::capture::ensure_desktop_ready().is_ok()
    {
        if ask.open && crate::files::opens_safely(&top.path) {
            match crate::apps::shell_open(&top.path) {
                Ok(()) => {
                    said = format!("Opened {}", top.name());
                    shown = format!("Opened {}\n{shown}", top.name());
                }
                Err(why) => return Some(Err(why)),
            }
        } else if let Err(why) = crate::files::reveal(&top.path) {
            return Some(Err(why));
        }
    }
    Some(Ok((shown, said, t0.elapsed().as_millis())))
}

/// Carry out a camera command and return the line to tell the user.
fn run_camera(
    cmd: crate::camera::Cmd,
    session: &mut dyn VisionModelSession,
    speaker: Option<&SpeakerHandle>,
    tk: &TakeoverHandle,
) -> Result<String, String> {
    use crate::camera::{self, Cmd};
    match cmd {
        Cmd::Hide => {
            camera::close();
            Ok("Camera off".into())
        }
        Cmd::Show => {
            camera::open()?;
            Ok("Camera on".into())
        }
        Cmd::SetName(name) => {
            camera::save_name(&name)?;
            if camera::label().is_some() {
                camera::set_label(Some(name.clone()));
            }
            Ok(format!("Name saved: {name}"))
        }
        Cmd::Label(text) => {
            camera::open()?;
            let text = text.unwrap_or_else(camera::user_name);
            camera::set_label(Some(text.clone()));
            Ok(if camera::sees_face(Duration::from_millis(1_500)) {
                format!("{text} is over your head")
            } else {
                format!("{text} is set. No face in view yet")
            })
        }
        Cmd::Unlabel => {
            camera::set_label(None);
            Ok("Label removed".into())
        }
        Cmd::FaceBox(on) => {
            if on {
                camera::open()?;
            }
            camera::set_face_box(on);
            Ok(if on { "Box is on your face".into() } else { "Box removed".into() })
        }
        Cmd::Ask(question) => {
            camera::open()?;
            // A camera that has just started needs a few frames to set its exposure.
            let end = Instant::now() + Duration::from_millis(1_200);
            while camera::frames_seen() < 12 && Instant::now() < end {
                std::thread::sleep(Duration::from_millis(30));
            }
            let frame = camera::frame_for_model(448)?;
            let ask = format!("This is a live photo from the user's webcam. {question}? Answer in one short sentence.");
            session.read_image(&frame, &ask, 60).map(|(text, _)| crate::voice::clean_for_speech(&text))
        }
        Cmd::Activity(request) => {
            camera::open()?;
            camera::set_banner(&["One moment"]);
            // The session is lent to the plan, then to each look and each ruling, in turn.
            let session = std::cell::RefCell::new(session);
            let mut think = |system: &str, user: &str, max_tokens: u32| {
                session.borrow_mut().think(system, user, max_tokens).map(|(text, ms)| {
                    eprintln!("[camera] thought for {ms} ms");
                    text
                })
            };
            let plan = match camera::plan_for(&request, &mut think) {
                Ok(plan) => plan,
                Err(why) => {
                    camera::set_banner(&[]);
                    return Err(why);
                }
            };
            let mut look = |frame: &crate::providers::TurnFrame, question: &str, max_tokens: u32| {
                session.borrow_mut().read_image(frame, question, max_tokens).map(|(text, ms)| {
                    eprintln!("[camera] look took {ms} ms: {text:?}");
                    text
                })
            };
            let mut say = |word: &str| {
                if let Some(sp) = speaker {
                    sp.speak(word);
                }
            };
            camera::run_plan(&plan, &mut look, &mut think, &mut say, &|| tk.is_killed())
        }
        Cmd::Play { wins } => {
            camera::open()?;
            let mut read = |frame: &crate::providers::TurnFrame, question: &str, max_tokens: u32| {
                session.read_image(frame, question, max_tokens).map(|(text, ms)| {
                    eprintln!("[camera] look took {ms} ms: {text:?}");
                    text
                })
            };
            let mut say = |word: &str| {
                if let Some(sp) = speaker {
                    sp.speak(word);
                }
            };
            camera::play(wins, &mut read, &mut say, &|| tk.is_killed())
        }
    }
}

/// A model turn made of nothing but single left clicks.
fn clicks_only(calls: &[crate::tools::ToolCall]) -> bool {
    let mut any = false;
    for tc in calls {
        if tc.name != "run_actions" {
            return false;
        }
        let Some(actions) = tc.args["actions"].as_array() else {
            return false;
        };
        for act in actions {
            let kind = act["kind"]
                .as_str()
                .or_else(|| act["action"].as_str())
                .or_else(|| act["type"].as_str())
                .unwrap_or("");
            let single = act["count"].as_u64().unwrap_or(1) <= 1;
            let left = act["button"].as_str().is_none_or(|b| b == "left");
            if !matches!(kind, "click" | "left_click" | "click_text") || !single || !left {
                return false;
            }
            any = true;
        }
    }
    any
}

/// Name of the control under the first click of a model turn.
fn clicked_label(calls: &[crate::tools::ToolCall], monitor: crate::capture::Rect) -> Option<String> {
    let act = calls.first()?.args["actions"].as_array()?.first()?;
    let (x, y) = (act["x"].as_f64()? as i32, act["y"].as_f64()? as i32);
    let (px, py) = actions::resolve_point(x, y, act["normalized"].as_bool().unwrap_or(false), monitor);
    ground::label_at_point(px, py).map(|l| l.trim().to_string())
}

/// The task itself asks for something to be done more than once.
fn wants_repeats(prompt: &str) -> bool {
    let low = prompt.to_ascii_lowercase();
    low.chars().any(|c| c.is_ascii_digit())
        || low
            .split(|c: char| !c.is_ascii_alphabetic())
            .any(|w| {
                matches!(
                    w,
                    "twice" | "thrice" | "times" | "again" | "until" | "till" | "every" | "each"
                        | "all" | "keep" | "repeat" | "repeatedly" | "more" | "several" | "few"
                        | "two" | "three" | "four" | "five" | "six" | "seven" | "eight" | "nine"
                        | "ten" | "next" | "previous" | "back" | "forward" | "up" | "down"
                        | "increase" | "decrease" | "raise" | "lower" | "louder" | "quieter"
                        | "through" | "double"
                )
            })
}

/// Where the keyboard focus was put by the model's last click or key press, as far as its own
/// actions tell: enough to see "the same text, typed at the same place again".
#[derive(Clone, Debug, Default, PartialEq)]
struct Place {
    /// What moved the focus: `click`, `click_text:file`, `keys:tab` ... (empty = nothing yet).
    how: String,
    at: Option<(f64, f64)>,
}

impl Place {
    /// Two clicks this close (model coordinates) land in the same field.
    const NEAR: f64 = 80.0;

    fn same_as(&self, other: &Place) -> bool {
        self.how == other.how
            && match (self.at, other.at) {
                (Some(a), Some(b)) => (a.0 - b.0).abs() <= Self::NEAR && (a.1 - b.1).abs() <= Self::NEAR,
                (None, None) => true,
                _ => false,
            }
    }
}

/// The `type` actions of a model turn, each with the place the focus is at when it runs.
/// `place` carries the focus across turns and is left at where this turn ends.
fn typing_steps(calls: &[crate::tools::ToolCall], place: &mut Place) -> Vec<(Place, String)> {
    let mut typed = Vec::new();
    for tc in calls.iter().filter(|tc| tc.name == "run_actions") {
        let Some(actions) = tc.args["actions"].as_array() else {
            continue;
        };
        for act in actions {
            let Some(kind) = act["kind"]
                .as_str()
                .or_else(|| act["action"].as_str())
                .or_else(|| act["type"].as_str())
            else {
                continue;
            };
            match kind {
                "type" | "type_text" => {
                    if let Some(text) = act["text"].as_str() {
                        typed.push((place.clone(), text.to_string()));
                    }
                }
                "keys" | "key" | "hotkey" | "press" => {
                    // Tab, Enter, Ctrl+A ... move the focus or change what typing does.
                    let combo = act["combo"].as_str().or_else(|| act["keys"].as_str()).unwrap_or("");
                    *place = Place {
                        how: format!("{}+keys:{}", place.how, combo.to_ascii_lowercase()),
                        at: place.at,
                    };
                }
                k if k.contains("click") => {
                    let at = act["x"].as_f64().zip(act["y"].as_f64());
                    let label = act["text"].as_str().unwrap_or("").to_ascii_lowercase();
                    *place = Place {
                        how: if at.is_some() { "click".to_string() } else { format!("{k}:{label}") },
                        at,
                    };
                }
                _ => {}
            }
        }
    }
    typed
}

/// Read the rock paper scissors hand in every picture of a folder, the way a round does, and
/// print `file<TAB>sign<TAB>ms` for each. Lets the reading be scored on known pictures.
pub fn run_read_hands(cfg: &RunConfig, dir: &std::path::Path) -> Result<(), String> {
    crate::capture::process_setup();
    let (resolved, _managed) = resolve_or_boot_backend(cfg)?;
    let mut session = providers::open_http_session(&resolved, cfg.local_only)?;
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| matches!(x.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg"))
        })
        .collect();
    files.sort();
    for path in files {
        let img = crate::camera::load_picture(&path.to_string_lossy())?;
        let t0 = Instant::now();
        let mut look = |frame: &providers::TurnFrame, question: &str, max_tokens: u32| {
            session.read_image(frame, question, max_tokens).map(|(text, _)| text)
        };
        let sign = crate::camera::read_hand(&img, &mut look)?.map_or("none", |h| h.word());
        println!(
            "{}\t{sign}\t{}",
            path.file_name().and_then(|n| n.to_str()).unwrap_or(""),
            t0.elapsed().as_millis()
        );
    }
    Ok(())
}

/// System diagnostics: monitors, DPI, installed Vulkan llama-server + local models, live servers, API keys.
pub fn run_doctor(cfg: &RunConfig) -> Result<(), String> {
    println!("Clippy Clappy v{} — Doctor", env!("CARGO_PKG_VERSION"));
    let mons = monitors();
    println!("Monitors ({}):", mons.len());
    for m in &mons {
        println!(
            "  #{} {} [{}x{} at ({},{})] scale={}%",
            m.index,
            if m.primary { "PRIMARY" } else { "secondary" },
            m.rect.w(),
            m.rect.h(),
            m.rect.l,
            m.rect.t,
            m.scale
        );
    }

    match local_server::find_installed_assets() {
        Some(a) => {
            let lora_s = a
                .lora_gguf
                .as_ref()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .unwrap_or("none");
            println!(
                "Installed local engine: {} · model={} · mmproj={} · lora={}",
                a.server_exe.display(),
                a.model_name,
                a.mmproj_gguf
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str())
                    .unwrap_or("none"),
                lora_s
            );
            println!(
                "Model placement: needs {} MiB of a card; would start on {}",
                local_server::need_mib(&a),
                local_server::placement_now(&a).words()
            );
        }
        None => println!("Installed local engine: {}", local_server::install_gap()),
    }
    if let Some(server) = local_server::installed_server_exe() {
        let screen = local_server::display_adapter().unwrap_or_else(|| "unknown".into());
        let devices = local_server::list_devices(&server);
        println!("Graphics cards llama-server lists ({}; the screen is on {screen}):", devices.len());
        for d in &devices {
            println!("  {}: {} ({} MiB, {} MiB free)", d.id, d.name, d.total_mib, d.free_mib);
        }
    }
    if local_server::health_ok(DEFAULT_LOCAL_PORT)
        && let Some((device, name, why)) = local_server::running_state()
    {
        let why = if why.is_empty() { String::new() } else { format!(": {why}") };
        println!("Clippy Clappy's server runs on {name} ({device}{why})");
    }

    let locals = providers::discover_local_servers();
    if locals.is_empty() {
        println!("Running local servers: none on 127.0.0.1 (auto-starts llama-server if installed)");
    } else {
        println!("Running local servers ({}):", locals.len());
        for s in &locals {
            println!(
                "  {} at {} ({} models, preferred={:?})",
                s.kind, s.endpoint, s.models.len(), s.preferred_model
            );
        }
    }

    println!(
        "Cloud API keys: OPENAI={} ANTHROPIC={} GEMINI={} OPENROUTER={}",
        std::env::var("OPENAI_API_KEY").is_ok_and(|v| !v.trim().is_empty()),
        std::env::var("ANTHROPIC_API_KEY").is_ok_and(|v| !v.trim().is_empty()),
        std::env::var("GEMINI_API_KEY").is_ok_and(|v| !v.trim().is_empty())
            || std::env::var("GOOGLE_API_KEY").is_ok_and(|v| !v.trim().is_empty()),
        std::env::var("OPENROUTER_API_KEY").is_ok_and(|v| !v.trim().is_empty()),
    );

    match providers::resolve_backend(cfg) {
        Ok(r) => println!(
            "Active backend: {} -> {} (local={})",
            r.label, r.endpoint, r.is_local
        ),
        Err(e) => println!("Active backend: {e}"),
    }
    Ok(())
}

/// Fast end-to-end smoke check (capture latency, live overlay OS window, grounding, and model reply).
pub fn run_smoke_test(cfg: &RunConfig) -> Result<(), String> {
    let mut stream = ScreenStream::open(
        cfg.monitor_index,
        cfg.max_edge,
        cfg.jpeg_quality,
        cfg.extra_private.clone(),
    )?;
    let mon = stream.monitor().clone();

    let t0 = Instant::now();
    let f1 = match stream.next_frame(true)? {
        FramePoll::Frame(f) => f,
        FramePoll::Unchanged => return Err("cold frame returned unchanged".into()),
    };
    let cold_ms = t0.elapsed().as_millis();

    let t1 = Instant::now();
    let f2 = match stream.next_frame(true)? {
        FramePoll::Frame(f) => f,
        FramePoll::Unchanged => return Err("warm frame returned unchanged".into()),
    };
    let warm_ms = t1.elapsed().as_millis();

    let t2 = Instant::now();
    let idle = matches!(stream.next_frame(false)?, FramePoll::Unchanged);
    let idle_ms = t2.elapsed().as_millis();

    let tc = Instant::now();
    let crop_kb = stream
        .crop_around(
            mon.rect.l + mon.rect.w() / 2,
            mon.rect.t + mon.rect.h() / 2,
            560,
        )
        .map(|(b, _)| b.len() / 1024)
        .unwrap_or(0);
    let crop_ms = tc.elapsed().as_millis();

    let tg = Instant::now();
    let ui = ground::read_screen_ui(None, mon.rect, 30, &cfg.extra_private);
    let ground_ms = tg.elapsed().as_millis();
    let ui_count = ui["elements"].as_array().map_or(0, Vec::len);
    let ui_src = ui["source"].as_str().unwrap_or("none");

    let ov_info = verify_live_window(mon.rect, mon.scale);

    println!(
        "Capture: WGC={} · cold={}ms · warm={}ms ({}x{}, {} KB, masked={}) · idle_skip={} ({}ms) · 560px_crop={}ms ({} KB)",
        stream.using_wgc(),
        cold_ms,
        warm_ms,
        f2.width,
        f2.height,
        f2.jpeg.len() / 1024,
        f2.private_masked,
        idle,
        idle_ms,
        crop_ms,
        crop_kb
    );
    println!("Grounding: {ui_src} ({ui_count} elements) in {ground_ms}ms");
    println!("Overlay: {ov_info}");

    match resolve_or_boot_backend(cfg) {
        Ok((resolved, _srv)) => {
            let mut sess = providers::open_http_session(&resolved, cfg.local_only)?;
            let tw = Instant::now();
            sess.warmup_cache();
            let warm_cache_ms = tw.elapsed().as_millis();
            let tf = TurnFrame {
                jpeg: f1.jpeg,
                width: f1.width,
                height: f1.height,
                grounding_text: None,
                activity_log: None,
            };
            let mut sink = |_s: &str| {};
            let turn = sess.step(
                Some("Inspect the screen and click the Start button or taskbar, or terminate if blocked."),
                Some(&tf),
                &[],
                &mut sink,
            )?;
            println!(
                "Model: {} · warmup={}ms · turn={}ms · tools={} · reply={:?}",
                resolved.label,
                warm_cache_ms,
                turn.latency_ms,
                turn.tool_calls.len(),
                turn.text.trim()
            );
        }
        Err(e) => {
            println!("Model: skipped ({e})");
        }
    }
    Ok(())
}

/// Pure local capture + downscale + privacy + JPEG encode + 560px crop + grounding micro-benchmark.
pub fn run_benchmark(cfg: &RunConfig) -> Result<(), String> {
    let mut stream = ScreenStream::open(
        cfg.monitor_index,
        cfg.max_edge,
        cfg.jpeg_quality,
        cfg.extra_private.clone(),
    )?;
    let mon = stream.monitor().clone();
    let _ = stream.next_frame(true)?;

    let runs = 10u32;
    let mut times = Vec::with_capacity(runs as usize);
    let mut last_kb = 0usize;
    let mut dims = (0u32, 0u32);
    for _ in 0..runs {
        let t = Instant::now();
        if let FramePoll::Frame(f) = stream.next_frame(true)? {
            last_kb = f.jpeg.len() / 1024;
            dims = (f.width, f.height);
        }
        times.push(t.elapsed().as_micros() as f64 / 1000.0);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let median = times[times.len() / 2];
    let min = times[0];
    let max = times[times.len() - 1];

    let tc = Instant::now();
    let crop_kb = stream
        .crop_around(
            mon.rect.l + mon.rect.w() / 2,
            mon.rect.t + mon.rect.h() / 2,
            560,
        )
        .map(|(b, _)| b.len() / 1024)
        .unwrap_or(0);
    let crop_us = tc.elapsed().as_micros();

    let ti = Instant::now();
    let idle_skipped = matches!(stream.next_frame(false)?, FramePoll::Unchanged);
    let idle_us = ti.elapsed().as_micros();

    let tg = Instant::now();
    let _ = ground::compact_grounding_summary(mon.rect, &cfg.extra_private);
    let ground_ms = tg.elapsed().as_millis();

    println!(
        "Benchmark ({}x{} @ {}% DPI -> {}x{}, q={}):",
        mon.rect.w(),
        mon.rect.h(),
        mon.scale,
        dims.0,
        dims.1,
        cfg.jpeg_quality
    );
    println!(
        "  WGC+Privacy+Downscale+JPEG (n={runs}): min={min:.1}ms · median={median:.1}ms · max={max:.1}ms · {last_kb} KB"
    );
    println!("  Native 560x560 zoom crop: {crop_us} us ({crop_kb} KB)");
    println!("  Idle unchanged poll: {idle_us} us (skipped={idle_skipped})");
    println!("  UIA/OCR grounding summary: {ground_ms} ms");
    Ok(())
}

fn rank_uia_candidates(prompt: &str, elements: &[ground::UiElement]) -> Vec<(usize, u32)> {
    const STOP: &[&str] = &[
        "click", "tap", "press", "select", "open", "hit", "the", "a", "an", "on", "to", "in",
        "at", "of", "for", "button", "tab", "link", "please", "me", "my", "this", "that",
    ];
    let tokens: Vec<String> = prompt
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| t.len() >= 2 && !STOP.contains(t))
        .map(str::to_string)
        .collect();
    if tokens.is_empty() {
        return Vec::new();
    }
    let joined = tokens.join(" ");
    let mut scored: Vec<(usize, u32)> = Vec::new();
    for (idx, el) in elements.iter().enumerate() {
        let name = el.name.to_ascii_lowercase();
        let mut score = 0u32;
        if name == joined {
            score = 120;
        } else if name.contains(&joined) {
            score = 95;
        } else {
            let mut hits = 0u32;
            for t in &tokens {
                if name.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| w == t) {
                    hits += 1;
                    score += 45;
                } else if t.len() >= 4 && name.contains(t.as_str()) {
                    hits += 1;
                    score += 25;
                }
            }
            if hits == tokens.len() as u32 && hits > 0 {
                score += 25;
            }
        }
        if score >= 25 {
            scored.push((idx, score));
        }
    }
    scored.sort_by_key(|a| std::cmp::Reverse(a.1));
    scored
}

fn format_tool_outcome_lines(result: &Value, dry_run: bool) -> Vec<String> {
    let mut lines = Vec::new();
    let stopped = result["stopped"].as_str();
    if let Some(arr) = result["log"].as_array() {
        for item in arr {
            let Some(msg) = item.as_str() else {
                continue;
            };
            // Avoid printing the same refusal twice when `stopped` carries the exact message.
            if let Some(why) = stopped
                && msg.ends_with(why)
            {
                continue;
            }
            let tag = if dry_run { "[dry-run]" } else { "[action]" };
            lines.push(format!("{tag} {msg}"));
        }
    }
    if let Some(why) = stopped {
        lines.push(format!("[blocked] {why}"));
    } else if let Some(err) = result["error"].as_str() {
        lines.push(format!("[tool-error] {err}"));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_is_heard_by_whatever_runs_and_a_note_is_passed_on() {
        let watch = TakeoverWatch::mock();
        let (tx, rx) = mpsc::channel::<String>();
        let ask = || heard_meanwhile(Some(&rx), &watch.handle());
        assert_eq!(ask(), Ok(None));
        tx.send("use the second one".into()).unwrap();
        tx.send("and hurry".into()).unwrap();
        assert_eq!(ask(), Ok(Some("use the second one. and hurry".into())));
        tx.send("Stop!".into()).unwrap();
        assert!(ask().is_err() && !watch.handle().wants_quit());
        tx.send("quit".into()).unwrap();
        assert!(ask().is_err() && watch.handle().wants_quit());
    }

    /// The gate against pages with known places (`CLAPPY_PAGES`: a folder of `<page>.bgra` at
    /// 1920 px wide and `targets.json`), with the model that is running, or the one at
    /// `CLAPPY_ENDPOINT` called `CLAPPY_MODEL`.
    #[test]
    #[ignore = "needs the model server and pages to look at"]
    fn gate_on_pages() {
        let dir = std::path::PathBuf::from(std::env::var("CLAPPY_PAGES").unwrap());
        let _com = crate::capture::ComMtaGuard::enter();
        let all: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("targets.json")).unwrap()).unwrap();
        let mut session = crate::providers::lazy::LazySession::new(RunConfig {
            local_only: true,
            endpoint: std::env::var("CLAPPY_ENDPOINT").ok(),
            model: std::env::var("CLAPPY_MODEL").ok(),
            ..RunConfig::default()
        });
        session.ensure().unwrap();
        let enc = crate::capture::WicEncoder::new().unwrap();
        let (mut kept, mut right, mut stopped, mut wrong, mut unseen, mut absent) = (0, 0, 0, 0, 0, 0);
        for (page, targets) in all.as_object().unwrap() {
            let px = std::fs::read(dir.join(format!("{page}.bgra"))).unwrap();
            let img = crate::capture::Image { w: 1920, h: (px.len() / 7680) as u32, px };
            let frame = enc.encode_jpeg(&crate::capture::downscale_fast(&img, 960, img.h / 64 * 32), 80).unwrap();
            let list = targets.as_array().unwrap();
            let mid = |t: &serde_json::Value| (((t[1].as_f64().unwrap() + t[3].as_f64().unwrap()) / 2.0) as i32, ((t[2].as_f64().unwrap() + t[4].as_f64().unwrap()) / 2.0) as i32);
            for (i, t) in list.iter().enumerate().step_by(2) {
                let gate = Gate::Thing(t[0].as_str().unwrap().into());
                let ask = |at: (i32, i32)| session.yes(&enc.encode_jpeg(&crate::capture::ring_spot(&img, at.0, at.1, 100), 85).unwrap(), &gate.question().unwrap()).unwrap() >= gate.sure();
                right += 1;
                kept += usize::from(ask(mid(t)));
                wrong += 1;
                stopped += usize::from(!ask(mid(&list[(i + list.len() / 2) % list.len()])));
            }
            for what in ["the penguin", "hedge", "the Netflix link", "a photo of a dog", "the blue car", "the Start recording button"] {
                absent += 1;
                unseen += usize::from(session.yes(&frame, &format!("Is this on the screen: {what}? Answer yes or no.")).unwrap() < 0.5);
            }
        }
        eprintln!("right clicks kept {kept}/{right}, wrong stopped {stopped}/{wrong}, absent things said to be absent {unseen}/{absent}");
        assert!(kept * 10 >= right * 9 && stopped * 10 >= wrong * 8 && unseen * 10 >= absent * 8);
    }


    #[test]
    fn a_repeated_click_ends_the_task_unless_the_task_asks_for_repeats() {
        let call = |actions: Value| ToolCall {
            id: "1".into(),
            name: "run_actions".into(),
            args: json!({ "actions": actions }),
        };
        let click = json!({"kind": "click", "x": 500, "y": 500, "button": "left", "count": 1});
        assert!(clicks_only(&[call(json!([click]))]));
        assert!(!clicks_only(&[call(json!([{"kind": "click", "x": 1, "y": 1, "count": 2}]))]));
        assert!(!clicks_only(&[call(json!([{"kind": "click", "x": 1, "y": 1, "button": "right"}]))]));
        assert!(!clicks_only(&[call(json!([click, {"kind": "type", "text": "a"}]))]));
        assert!(!clicks_only(&[call(json!([{"kind": "scroll", "dy": -3}]))]));
        assert!(!clicks_only(&[]));

        for task in ["press the save button", "click the blue icon", "open the settings page"] {
            assert!(!wants_repeats(task), "{task}");
        }
        for task in [
            "click next 3 times",
            "click the plus button twice",
            "keep clicking next until the end",
            "turn the volume up",
            "go to the next page",
            "close all tabs",
        ] {
            assert!(wants_repeats(task), "{task}");
        }
    }

    #[test]
    fn same_text_at_the_same_place_is_a_repeat_but_a_second_field_is_not() {
        let turn = |actions: Value| {
            vec![crate::tools::ToolCall {
                id: "t".into(),
                name: "run_actions".into(),
                args: json!({ "actions": actions }),
            }]
        };
        let repeat = |log: &[(Place, String)], steps: &[(Place, String)]| {
            steps.iter().any(|(p, t)| log.iter().any(|(lp, lt)| lt == t && lp.same_as(p)))
        };
        let mut place = Place::default();
        let mut log = typing_steps(&turn(json!([{"kind": "click", "x": 500, "y": 400}])), &mut place);
        log.extend(typing_steps(&turn(json!([{"kind": "type", "text": "hello world"}])), &mut place));
        assert_eq!(log.len(), 1);

        // click near the same spot, same text: the model is looping
        let mut again = place.clone();
        let steps = typing_steps(
            &turn(json!([{"kind": "click", "x": 530, "y": 410}, {"kind": "type", "text": "hello world"}])),
            &mut again,
        );
        assert!(repeat(&log, &steps));
        // no click at all, same text
        assert!(repeat(&log, &typing_steps(&turn(json!([{"kind": "type", "text": "hello world"}])), &mut place.clone())));

        // another field (far click, or Tab), same text: "confirm e-mail" must still work
        let mut far = place.clone();
        let steps = typing_steps(
            &turn(json!([{"kind": "click", "x": 500, "y": 700}, {"kind": "type", "text": "hello world"}])),
            &mut far,
        );
        assert!(!repeat(&log, &steps));
        let mut tabbed = place.clone();
        let steps = typing_steps(
            &turn(json!([{"kind": "keys", "combo": "tab"}, {"kind": "type", "text": "hello world"}])),
            &mut tabbed,
        );
        assert!(!repeat(&log, &steps));
        // other text at the same place
        assert!(!repeat(&log, &typing_steps(&turn(json!([{"kind": "type", "text": "bye"}])), &mut place.clone())));
    }

    #[test]
    fn formats_action_dry_run_and_blocked_outcomes() {
        let ok = json!({
            "ok": true,
            "stopped": null,
            "log": ["clicked (100,200) left x1"]
        });
        assert_eq!(
            format_tool_outcome_lines(&ok, false),
            vec!["[action] clicked (100,200) left x1"]
        );

        let dry = json!({
            "ok": true,
            "stopped": null,
            "log": ["dry-run click (100,200) left x1"]
        });
        assert_eq!(
            format_tool_outcome_lines(&dry, true),
            vec!["[dry-run] dry-run click (100,200) left x1"]
        );

        let blocked = json!({
            "ok": false,
            "stopped": "refused: target point is inside a private/password-manager window",
            "log": ["step #0: refused: target point is inside a private/password-manager window"]
        });
        assert_eq!(
            format_tool_outcome_lines(&blocked, false),
            vec!["[blocked] refused: target point is inside a private/password-manager window"]
        );
    }
}

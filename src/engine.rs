//! Ultimate hybrid desktop-control engine (GUI-Owl-1.5 + OpenDive + Skydive):
//! - 0-ms local reflexes before any model call (open apps, URLs, search, scroll, shortcuts)
//! - Managed local Vulkan `llama-server` auto-start (zero flashing windows) + KV prefix warmup
//! - Persistent WGC capture (~17 ms on 2880x1800, 28-px ViT patch aligned) + privacy blackout
//! - Magnetic UIA Snap (~2 ms) + 2x Native-Res Zoom-In Crop Refinement (<3 ms crop + 1-shot refine)
//! - Direct UIA InvokePattern + `wait_for` + screen-change settle detection + stuck-loop self-recovery.

use crate::actions::{self, ActionHooks};
use crate::capture::{FramePoll, Rect, ScreenStream, monitors};
use crate::composer::FloatingComposer;
use crate::config::{BackendKind, RunConfig, Speed};
use crate::ground;
use crate::local_server::{self, DEFAULT_LOCAL_PORT, ManagedLlamaServer};
use crate::overlay::{ClappyOverlay, OverlayHandle, StatusMode, verify_live_window};
use crate::playbook;
use crate::providers::{
    self, ResolvedBackend, ToolResultMsg, TurnFrame, UiaPick, VisionModelSession,
};
use crate::reflex::{self, Intent};
use crate::rl;
use crate::takeover::{TakeoverEvent, TakeoverHandle, TakeoverWatch};
use crate::tools::{ToolCall, execute_tool};
use crate::voice::{Speaker, SpeakerHandle, VoiceEvent, VoiceListener};
use crate::watcher::ActivityWatcher;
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
            && let Some(assets) = local_server::find_installed_assets()
        {
            return boot_managed_server(assets, cfg.model.as_deref());
        }
        return Ok((resolved, None));
    }

    if cfg.auto_server
        && matches!(cfg.backend, BackendKind::Auto | BackendKind::Local)
        && cfg.endpoint.is_none()
        && let Some(assets) = local_server::find_installed_assets()
    {
        return boot_managed_server(assets, cfg.model.as_deref());
    }

    providers::resolve_backend(cfg).map(|r| (r, None))
}

fn boot_managed_server(
    assets: local_server::LocalModelAssets,
    override_model: Option<&str>,
) -> Result<(ResolvedBackend, Option<ManagedLlamaServer>), String> {
    let t0 = Instant::now();
    eprintln!(
        "[server] starting local Vulkan llama-server ({}) on 127.0.0.1:{DEFAULT_LOCAL_PORT}...",
        assets.model_name
    );
    let srv = ManagedLlamaServer::start(&assets, DEFAULT_LOCAL_PORT, 4096)?;
    let model = override_model
        .map(str::to_string)
        .unwrap_or_else(|| srv.model_name.clone());
    eprintln!(
        "[server] ready in {} ms (Vulkan GPU offload, Flash Attention ON)",
        t0.elapsed().as_millis()
    );
    let resolved = ResolvedBackend {
        kind: BackendKind::Local,
        label: format!("llama.cpp ({model})"),
        endpoint: srv.endpoint.clone(),
        model,
        api_key: None,
        is_local: true,
    };
    Ok((resolved, Some(srv)))
}

/// Start a persistent local Vulkan `llama-server` daemon (`--server-start`).
pub fn start_local_server_detached() -> Result<(), String> {
    if local_server::health_ok(DEFAULT_LOCAL_PORT) {
        println!("Local llama-server is already running on http://127.0.0.1:{DEFAULT_LOCAL_PORT}");
        return Ok(());
    }
    let assets = local_server::find_installed_assets()
        .ok_or("no local llama-server.exe + GGUF model found under %LOCALAPPDATA%\\ClippyClappy")?;
    let t0 = Instant::now();
    let srv = ManagedLlamaServer::start_detached(&assets, DEFAULT_LOCAL_PORT, 4096)?;
    println!(
        "Started local Vulkan llama-server ({}) on http://127.0.0.1:{} in {} ms",
        srv.model_name,
        srv.port,
        t0.elapsed().as_millis()
    );
    srv.detach();
    Ok(())
}

/// Main entrypoint: runs 0-ms reflexes immediately, otherwise boots/connects the local Vulkan or
/// cloud vision model and runs the hybrid Magnetic-Snap + Zoom-Refine control loop.
pub fn run(cfg: RunConfig) -> Result<(), String> {
    if cfg.once
        && cfg.use_reflexes
        && let Some(prompt) = &cfg.initial_prompt
        && let Some(plan) = reflex::try_match(prompt)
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
            sp.handle().speak(&plan.summary);
            std::thread::sleep(Duration::from_millis(900));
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
                4096,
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
            let h = sp.handle();
            h.speak(&reply);
            let wait_end = Instant::now() + Duration::from_secs(10);
            std::thread::sleep(Duration::from_millis(120));
            while h.is_speaking() && Instant::now() < wait_end {
                std::thread::sleep(Duration::from_millis(40));
            }
        } else if overlay.is_some() {
            std::thread::sleep(Duration::from_secs(4));
        }
        return Ok(());
    }

    let (resolved, _managed_srv) = resolve_or_boot_backend(&cfg)?;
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
    ov.set_status(StatusMode::Listening, &resolved.label);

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

    let mut session = providers::open_http_session(&resolved, cfg.local_only)?;
    session.warmup_cache();
    eprintln!(
        "[ready] {} · {}x{} @ {}% DPI · WGC={} · snap={} · zoom={} · reflexes={} · local_only={}",
        session.label(),
        monitor.rect.w(),
        monitor.rect.h(),
        monitor.scale,
        stream.using_wgc(),
        cfg.magnetic_snap,
        cfg.zoom_refine,
        cfg.use_reflexes,
        cfg.local_only
    );

    let speaker = if cfg.speak_replies || cfg.use_voice {
        Some(Speaker::start())
    } else {
        None
    };
    let spk = speaker.as_ref().map(Speaker::handle);

    let (steer_tx, steer_rx) = mpsc::channel::<String>();
    let _composer = if !cfg.once && cfg.use_composer {
        Some(FloatingComposer::start(
            monitor.rect,
            monitor.scale,
            steer_tx.clone(),
        ))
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
                while let Ok(ev) = vrx.recv() {
                    match ev {
                        VoiceEvent::Ready => eprintln!("[voice] listening (offline SAPI mic)"),
                        VoiceEvent::Partial(p) => {
                            if let Some(s) = &spk_v
                                && s.is_speaking()
                            {
                                s.stop();
                            }
                            ov_v.set_caption(&p);
                        }
                        VoiceEvent::Final(f) => {
                            if let Some(s) = &spk_v {
                                s.stop();
                            }
                            eprintln!("[heard] {f}");
                            if tx_voice.send(f).is_err() {
                                break;
                            }
                        }
                        VoiceEvent::Error(e) => {
                            eprintln!("[voice] error: {e}");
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
                for line in stdin.lock().lines().map_while(Result::ok) {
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
            &mut *session,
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
            return Ok(());
        }
    }

    if cfg.once {
        return Err("--once requires an initial prompt".into());
    }

    let mut stdout = io::stdout();
    let mut need_prompt = true;
    loop {
        if tk.is_killed() {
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
        if tk.is_paused() {
            tk.resume();
        }
        let mut sink = |_ev: TaskEvent| {};
        let last_hwnd = _composer
            .as_ref()
            .map_or(0, FloatingComposer::last_target_hwnd);
        if let Err(e) = execute_task_events(
            &cfg,
            &mut *session,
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
    let monitor_rect = stream.monitor().rect;

    // 0. Conversational & Active-Agent Inspection Fast-Paths
    match reflex::classify_intent(prompt) {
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
            let (reply, ms) = session.chat_reply(prompt, Some(&f), &mut on_tok)?;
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

    if cfg.use_reflexes
        && let Some(plan) = reflex::try_match(prompt)
    {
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

    // 1c. Smart Pre-Launch Prefix: e.g. "Open Settings and check Windows Update" or "Open YouTube and ..."
    // launches in ~15 ms BEFORE Turn 1 so the model starts right inside the target app/site!
    let mut active_prompt = prompt.to_string();
    let mut did_prelaunch = false;
    if cfg.use_reflexes
        && let Some((pre_plan, remaining_task)) = reflex::extract_launch_prefix(prompt)
    {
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
        if out.stopped.is_none() {
            eprintln!(
                "[pre-launch {}ms] {} -> handing off to model",
                t0.elapsed().as_millis(),
                pre_plan.summary
            );
            active_prompt = remaining_task;
            did_prelaunch = true;
            stream.wait_until_settled(Duration::from_millis(220));
        }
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

        // Tier-1b: Compact Top-6 `localdive` single-pass router (~250-400 ms, ~50 tokens!).
        if !scored.is_empty() {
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
                        let act = vec![
                            actions::Action::Click {
                                x: el.px,
                                y: el.py,
                                button: "left".into(),
                                count: 1,
                                normalized: false,
                            },
                            actions::Action::Type { text: text.clone() },
                            actions::Action::Keys {
                                combo: "enter".into(),
                            },
                        ];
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

    let mut pending_user: Option<&str> = Some(&active_prompt);
    let mut pending_results: Vec<ToolResultMsg> = Vec::new();
    let mut need_frame = true;
    let mut use_som_this_turn = false;
    let mut last_action_sig = String::new();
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

    for step_idx in 1..=cfg.max_steps {
        // Non-blocking mid-task user steering (OpenDive pattern): type anytime while running!
        if let Some(rx) = steer_rx {
            while let Ok(steer) = rx.try_recv() {
                let s = steer.trim();
                if s.is_empty() {
                    continue;
                }
                if s.eq_ignore_ascii_case("stop") || s.eq_ignore_ascii_case("cancel") {
                    ov.set_status(StatusMode::Listening, session.label());
                    return Err("stopped by user".into());
                }
                if s.eq_ignore_ascii_case("quit") || s.eq_ignore_ascii_case("exit") {
                    tk.kill("user quit");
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

        if turn.tool_calls.is_empty() {
            let reply_clean = crate::voice::clean_for_speech(&turn.text);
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
            if out.finished {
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

        if mutated {
            let saw_change = stream.wait_until_settled(max_settle(cfg.speed));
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
        Some(a) => println!(
            "Installed local engine: {} · model={} · mmproj={}",
            a.server_exe.display(),
            a.model_name,
            a.mmproj_gguf
                .as_ref()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .unwrap_or("none")
        ),
        None => println!("Installed local engine: none found under %LOCALAPPDATA%\\ClippyClappy"),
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

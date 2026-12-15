//! Fast hybrid desktop-control engine:
//! - Persistent WGC capture + cached WIC JPEG encoding + privacy masking
//! - Optional parallel UIA/OCR grounding map attached to every frame so ANY model hits exact pixels
//! - Keep-Alive HTTP session loop + Gemini Live real-time streaming dispatch
//! - Built-in `--doctor`, `--smoke-test`, and `--benchmark` diagnostics.

use crate::audio::{LiveMic, LiveSpeaker, SPEAKER_RATE};
use crate::capture::{FramePoll, ScreenStream, monitors};
use crate::config::{BackendKind, RunConfig, Speed};
use crate::ground;
use crate::overlay::{ClappyOverlay, StatusMode, verify_live_window};
use crate::providers::{
    self, ResolvedBackend, ToolResultMsg, TurnFrame, VisionModelSession, gemini_live,
};
use crate::takeover::{TakeoverEvent, TakeoverHandle, TakeoverWatch};
use crate::tools::execute_tool;
use std::io::{self, BufRead, Write};
use std::time::{Duration, Instant};

/// Main entrypoint: resolves backend (respecting `--local-only`) and starts either the
/// real-time Gemini Live streaming loop or the fast Keep-Alive hybrid turn loop.
pub fn run(cfg: RunConfig) -> Result<(), String> {
    let resolved = providers::resolve_backend(&cfg)?;
    if resolved.kind == BackendKind::GeminiLive {
        return gemini_live::run_live_session(&cfg, &resolved);
    }
    run_turn_loop(&cfg, &resolved)
}

fn settle_delay(speed: Speed) -> Duration {
    match speed {
        Speed::Fastest => Duration::from_millis(55),
        Speed::Default => Duration::from_millis(95),
        Speed::Deliberate => Duration::from_millis(160),
    }
}

fn capture_turn_frame(
    stream: &mut ScreenStream,
    hybrid_grounding: bool,
    extra_private: &[String],
) -> Result<(TurnFrame, u128, u128), String> {
    let monitor_rect = stream.monitor().rect;
    let extra = extra_private.to_vec();

    // Run UIA/OCR grounding concurrently with WGC+JPEG capture so grounding adds near-zero latency!
    let ground_handle = if hybrid_grounding {
        Some(std::thread::spawn(move || {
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
        },
        cap_ms,
        ground_ms,
    ))
}

fn run_turn_loop(cfg: &RunConfig, resolved: &ResolvedBackend) -> Result<(), String> {
    let mut stream = ScreenStream::open(
        cfg.monitor_index,
        cfg.max_edge,
        cfg.jpeg_quality,
        cfg.extra_private.clone(),
    )?;
    let monitor = stream.monitor().clone();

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

    let mut session = providers::open_http_session(resolved, cfg.local_only)?;
    eprintln!(
        "[ready] {} · {}x{} @ {}% DPI · WGC={} · grounding={} · local_only={}",
        session.label(),
        monitor.rect.w(),
        monitor.rect.h(),
        monitor.scale,
        stream.using_wgc(),
        cfg.hybrid_grounding,
        cfg.local_only
    );

    if let Some(prompt) = &cfg.initial_prompt {
        execute_task(cfg, &mut *session, &mut stream, &tk, &ov, prompt)?;
        if cfg.once {
            return Ok(());
        }
    }

    if cfg.once {
        return Err("--once requires an initial prompt".into());
    }

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    loop {
        if tk.is_killed() {
            break;
        }
        print!("clippy-clappy> ");
        let _ = stdout.flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => return Err(format!("stdin: {e}")),
        }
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
        if let Err(e) = execute_task(cfg, &mut *session, &mut stream, &tk, &ov, cmd) {
            eprintln!("[error] {e}");
            ov.set_status(StatusMode::Listening, session.label());
        }
    }

    Ok(())
}

fn execute_task(
    cfg: &RunConfig,
    session: &mut dyn VisionModelSession,
    stream: &mut ScreenStream,
    tk: &TakeoverHandle,
    ov: &crate::overlay::OverlayHandle,
    prompt: &str,
) -> Result<(), String> {
    let monitor_rect = stream.monitor().rect;
    let mut pending_user: Option<&str> = Some(prompt);
    let mut pending_results: Vec<ToolResultMsg> = Vec::new();
    let mut need_frame = true;

    for step_idx in 1..=cfg.max_steps {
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
            let (f, c, g) = capture_turn_frame(stream, cfg.hybrid_grounding, &cfg.extra_private)?;
            (Some(f), c, g)
        } else {
            (None, 0, 0)
        };

        let turn = session.step(pending_user.take(), frame_opt.as_ref(), &pending_results)?;
        pending_results.clear();

        eprintln!(
            "[step {step_idx}] capture={cap_ms}ms ground={ground_ms}ms model={}ms tools={}",
            turn.latency_ms,
            turn.tool_calls.len()
        );

        if !turn.text.trim().is_empty() {
            println!("{}", turn.text.trim());
            let short: String = turn.text.trim().chars().take(72).collect();
            ov.set_caption(short);
        }

        if turn.tool_calls.is_empty() {
            ov.set_status(StatusMode::Listening, session.label());
            return Ok(());
        }

        let mut mutated = false;
        let mut finished = false;
        for tc in &turn.tool_calls {
            let out = execute_tool(
                &tc.name,
                &tc.args,
                monitor_rect,
                cfg.speed,
                tk,
                ov,
                &cfg.extra_private,
                cfg.dry_run,
            );
            if out.mutated_screen {
                mutated = true;
            }
            if out.finished {
                finished = true;
                if let Some(sum) = out.final_summary {
                    println!("[done] {sum}");
                }
            }
            pending_results.push(ToolResultMsg {
                id: tc.id.clone(),
                name: tc.name.clone(),
                output: out.result,
            });
            if tk.is_killed() || tk.is_paused() {
                break;
            }
        }

        if finished {
            ov.set_status(StatusMode::Listening, session.label());
            return Ok(());
        }

        if mutated {
            std::thread::sleep(settle_delay(cfg.speed));
            need_frame = true;
        } else {
            // Non-mutating tool (e.g. read_screen_ui / annotate): skip redundant frame upload!
            need_frame = false;
        }
    }

    ov.set_status(StatusMode::Listening, session.label());
    Err(format!("reached max steps ({})", cfg.max_steps))
}

/// System diagnostics: monitors, DPI, local inference servers, cloud keys, audio endpoints, and privacy firewall.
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

    let locals = providers::discover_local_servers();
    if locals.is_empty() {
        println!("Local model servers: none detected on 127.0.0.1 (checked Ollama :11434, llama.cpp :8080/:8081, LM Studio :1234, vLLM :8000)");
    } else {
        println!("Local model servers ({}):", locals.len());
        for s in &locals {
            println!(
                "  {} at {} ({} models, preferred={:?})",
                s.kind,
                s.endpoint,
                s.models.len(),
                s.preferred_model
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
            "Resolved backend: {} -> {} (local={})",
            r.label, r.endpoint, r.is_local
        ),
        Err(e) => println!("Resolved backend: unavailable ({e})"),
    }

    let mic_str = match LiveMic::open() {
        Ok(_) => "ok (16 kHz mono)".to_string(),
        Err(e) => format!("unavailable ({e})"),
    };
    let spk_str = match LiveSpeaker::open(SPEAKER_RATE) {
        Ok(s) => format!("ok ({} Hz mix)", s.mix_rate()),
        Err(e) => format!("unavailable ({e}; captions fallback)"),
    };
    println!("Audio: mic={mic_str} · speaker={spk_str}");
    Ok(())
}

/// Fast local + live end-to-end smoke check (capture latency, live overlay OS window, grounding, and model round-trip).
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

    let tg = Instant::now();
    let ui = ground::read_screen_ui(None, mon.rect, 30, &cfg.extra_private);
    let ground_ms = tg.elapsed().as_millis();
    let ui_count = ui["elements"].as_array().map_or(0, Vec::len);
    let ui_src = ui["source"].as_str().unwrap_or("none");

    let ov_info = verify_live_window(mon.rect, mon.scale);

    println!(
        "Capture: WGC={} · cold={}ms · warm={}ms ({}x{}, {} KB, masked={}) · idle_skip={} ({}ms)",
        stream.using_wgc(),
        cold_ms,
        warm_ms,
        f2.width,
        f2.height,
        f2.jpeg.len() / 1024,
        f2.private_masked,
        idle,
        idle_ms
    );
    println!("Grounding: {ui_src} ({ui_count} elements) in {ground_ms}ms");
    println!("Overlay: {ov_info}");

    match providers::resolve_backend(cfg) {
        Ok(resolved) => {
            if resolved.kind == BackendKind::GeminiLive {
                let key = resolved.api_key.as_deref().unwrap_or("");
                let (setup_ms, reply) =
                    gemini_live::smoke_check(key, &resolved.model, &f1.jpeg, cfg.local_only)?;
                println!(
                    "Model: {} · setup={}ms · reply={:?}",
                    resolved.label, setup_ms, reply
                );
            } else {
                let mut sess = providers::open_http_session(&resolved, cfg.local_only)?;
                let tf = TurnFrame {
                    jpeg: f1.jpeg,
                    width: f1.width,
                    height: f1.height,
                    grounding_text: None,
                };
                let turn = sess.step(
                    Some("In 5 words or fewer, name the main app visible on screen. Do not call any tools."),
                    Some(&tf),
                    &[],
                )?;
                println!(
                    "Model: {} · turn={}ms · reply={:?}",
                    resolved.label,
                    turn.latency_ms,
                    turn.text.trim()
                );
            }
        }
        Err(e) => {
            println!("Model: skipped ({e})");
        }
    }
    Ok(())
}

/// Pure local capture + downscale + privacy + JPEG encode + grounding micro-benchmark (no network).
pub fn run_benchmark(cfg: &RunConfig) -> Result<(), String> {
    let mut stream = ScreenStream::open(
        cfg.monitor_index,
        cfg.max_edge,
        cfg.jpeg_quality,
        cfg.extra_private.clone(),
    )?;
    let mon = stream.monitor().clone();
    // Warm up
    let _ = stream.next_frame(true)?;

    let runs = 10u32;
    let mut times = Vec::with_capacity(runs as usize);
    let mut last_kb = 0usize;
    for _ in 0..runs {
        let t = Instant::now();
        if let FramePoll::Frame(f) = stream.next_frame(true)? {
            last_kb = f.jpeg.len() / 1024;
        }
        times.push(t.elapsed().as_micros() as f64 / 1000.0);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let median = times[times.len() / 2];
    let min = times[0];
    let max = times[times.len() - 1];

    let ti = Instant::now();
    let idle_skipped = matches!(stream.next_frame(false)?, FramePoll::Unchanged);
    let idle_us = ti.elapsed().as_micros();

    let tg = Instant::now();
    let _ = ground::compact_grounding_summary(mon.rect, &cfg.extra_private);
    let ground_ms = tg.elapsed().as_millis();

    println!(
        "Benchmark ({}x{} @ {}% DPI -> max_edge={}, q={}):",
        mon.rect.w(),
        mon.rect.h(),
        mon.scale,
        cfg.max_edge,
        cfg.jpeg_quality
    );
    println!(
        "  WGC+Privacy+Downscale+JPEG (n={runs}): min={min:.1}ms · median={median:.1}ms · max={max:.1}ms · {last_kb} KB"
    );
    println!("  Idle unchanged poll: {idle_us} us (skipped={idle_skipped})");
    println!("  UIA/OCR grounding summary: {ground_ms} ms");
    Ok(())
}

//! JSON-lines stdin/stdout IPC mode (`clippy-clappy --rpc`) for native host integrations
//! (such as Siege Vault's Tools > Clippy Clappy and Click to Do) while keeping Clippy Clappy
//! completely standalone in its own repository and binary.

use crate::capture::ScreenStream;
use crate::config::{BackendKind, RunConfig};
use crate::engine::{self, TaskEvent};
use crate::overlay::{ClappyOverlay, StatusMode};
use crate::providers;
use crate::takeover::{TakeoverEvent, TakeoverWatch};
use crate::voice::{Speaker, VoiceEvent, VoiceListener};
use crate::watcher::ActivityWatcher;
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn emit(v: Value) {
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{v}");
    let _ = out.flush();
}

/// With no model, a prompt that needs one looks for it again at most this often.
const MODEL_ASK_EVERY: Duration = Duration::from_secs(5);

enum RpcMsg {
    Cmd(Value),
    Voice(VoiceEvent),
    Eof,
}

pub fn run(mut cfg: RunConfig) -> Result<(), String> {
    cfg.use_composer = false;
    crate::apps::prewarm();
    // No model is no reason to end: opening, typing, finding and a window's own controls need
    // none. A prompt that does need one is answered "No local model" and asks again next time.
    let (mut resolved, mut _managed_srv) = match engine::resolve_or_boot_backend(&cfg) {
        Ok(pair) => pair,
        Err(_) => (no_model_backend(), None),
    };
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
            ov_cb.set_status(StatusMode::Paused, &why);
            emit(json!({"ev": "takeover", "kind": "paused", "reason": why}));
        }
        TakeoverEvent::Killed(why) => {
            ov_cb.set_status(StatusMode::Stopped, &why);
            emit(json!({"ev": "takeover", "kind": "killed", "reason": why}));
        }
        TakeoverEvent::None => {}
    });

    let speaker = Speaker::start();
    let spk = speaker.handle();

    let mut session: Box<dyn providers::VisionModelSession> = if resolved.model.is_empty() {
        Box::new(providers::NoModelSession)
    } else {
        providers::open_http_session(&resolved, cfg.local_only)?
    };
    session.warmup_cache();
    let mut model_asked = Instant::now();

    let (msg_tx, msg_rx) = mpsc::channel::<RpcMsg>();
    let (steer_tx, steer_rx) = mpsc::channel::<String>();

    // Optional initial voice listener
    let mut voice_listener: Option<VoiceListener> = None;
    let start_voice = |tx_main: &mpsc::Sender<RpcMsg>| -> VoiceListener {
        let (vtx, vrx) = mpsc::channel::<VoiceEvent>();
        let tx_fwd = tx_main.clone();
        std::thread::Builder::new()
            .name("clappy-rpc-voice".into())
            .spawn(move || {
                while let Ok(ev) = vrx.recv() {
                    if tx_fwd.send(RpcMsg::Voice(ev)).is_err() {
                        break;
                    }
                }
            })
            .ok();
        VoiceListener::start(vtx)
    };
    if cfg.use_voice {
        voice_listener = Some(start_voice(&msg_tx));
    }

    // Read JSON-line commands from stdin on a dedicated thread. "stop" and "steer" go to the
    // running task from here: the main loop is inside that task until it ends, so a "stop"
    // it handled used to arrive only after the task had finished (and then ended the next one).
    let tx_in = msg_tx.clone();
    let steer_in = steer_tx;
    std::thread::Builder::new()
        .name("clappy-rpc-in".into())
        .spawn(move || {
            let stdin = io::stdin();
            for line in stdin.lock().lines().map_while(Result::ok) {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                let Ok(v) = serde_json::from_str::<Value>(t) else { continue };
                match live_note(&v) {
                    Some(LiveNote::Stop) => {
                        let _ = steer_in.send("stop".into());
                    }
                    Some(LiveNote::Steer(text)) => {
                        let _ = steer_in.send(text);
                        continue;
                    }
                    None => {}
                }
                if tx_in.send(RpcMsg::Cmd(v)).is_err() {
                    break;
                }
            }
            let _ = tx_in.send(RpcMsg::Eof);
        })
        .ok();

    emit(json!({
        "ev": "ready",
        "version": env!("CARGO_PKG_VERSION"),
        "backend": resolved.label,
        "local": resolved.is_local,
        "voice": voice_listener.is_some(),
        "speak": cfg.speak_replies,
        "record_rl": cfg.record_rl,
    }));

    // One prompt. With no model yet, a prompt that turned out to need one asks for the model
    // again (at most every MODEL_ASK_EVERY: it may have been installed or started since) and runs
    // once more with it; otherwise the answer is "No local model".
    macro_rules! prompt {
        ($run_cfg:expr, $text:expr) => {{
            let waiting = resolved.model.is_empty();
            let no_model = run_rpc_prompt(
                $run_cfg,
                &mut *session,
                &mut stream,
                &watcher,
                &tk,
                &ov,
                &spk,
                $text,
                &steer_rx,
                waiting,
            );
            if no_model {
                let mut found = false;
                if model_asked.elapsed() >= MODEL_ASK_EVERY {
                    model_asked = Instant::now();
                    if let Ok((res, srv)) = engine::resolve_or_boot_backend(&cfg)
                        && let Ok(sess) = providers::open_http_session(&res, cfg.local_only)
                    {
                        resolved = res;
                        if srv.is_some() {
                            _managed_srv = srv;
                        }
                        session = sess;
                        session.warmup_cache();
                        found = true;
                    }
                }
                if found {
                    run_rpc_prompt(
                        $run_cfg,
                        &mut *session,
                        &mut stream,
                        &watcher,
                        &tk,
                        &ov,
                        &spk,
                        $text,
                        &steer_rx,
                        false,
                    );
                } else {
                    emit(json!({"ev": "error", "text": crate::local_server::NO_MODEL}));
                }
            }
        }};
    }

    loop {
        if tk.is_killed() {
            break;
        }
        let msg = match msg_rx.recv_timeout(Duration::from_millis(120)) {
            Ok(m) => m,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        match msg {
            RpcMsg::Eof => break,
            RpcMsg::Voice(ev) => match ev {
                VoiceEvent::Ready => {
                    emit(json!({"ev": "voice_state", "on": true}));
                }
                VoiceEvent::Partial(text) => {
                    // Instant barge-in: cut TTS the millisecond the user starts speaking.
                    if spk.is_speaking() {
                        spk.stop();
                    }
                    ov.set_caption(&text);
                    emit(json!({"ev": "heard", "final": false, "text": text}));
                }
                VoiceEvent::Final(text) => {
                    spk.stop();
                    emit(json!({"ev": "heard", "final": true, "text": text}));
                    if tk.is_paused() {
                        tk.resume();
                    }
                    prompt!(&cfg, &text);
                }
                VoiceEvent::Error(e) => {
                    voice_listener = None;
                    cfg.use_voice = false;
                    emit(json!({"ev": "voice_state", "on": false, "error": e}));
                }
            },
            RpcMsg::Cmd(v) => {
                let cmd = v["cmd"].as_str().unwrap_or("");
                match cmd {
                    "quit" => break,
                    "status" => {
                        emit(json!({
                            "ev": "status",
                            "backend": resolved.label,
                            "local": resolved.is_local,
                            "voice": voice_listener.is_some(),
                            "speak": cfg.speak_replies,
                            "record_rl": cfg.record_rl,
                            "paused": tk.is_paused(),
                        }));
                    }
                    "stop" | "cancel" => {
                        spk.stop();
                        // The running task (if any) got it from the reader; one sent while
                        // idle must not end the next task.
                        while steer_rx.try_recv().is_ok() {}
                        ov.set_status(StatusMode::Listening, session.label());
                        emit(json!({"ev": "stopped"}));
                    }
                    "voice" => {
                        let on = v["on"].as_bool().unwrap_or(false);
                        cfg.use_voice = on;
                        if on && voice_listener.is_none() {
                            voice_listener = Some(start_voice(&msg_tx));
                        } else if !on {
                            voice_listener = None;
                            emit(json!({"ev": "voice_state", "on": false}));
                        }
                    }
                    "speak" => {
                        let on = v["on"].as_bool().unwrap_or(false);
                        cfg.speak_replies = on;
                        if !on {
                            spk.stop();
                        }
                        emit(json!({"ev": "speak_state", "on": on}));
                    }
                    "record_rl" => {
                        cfg.record_rl = v["on"].as_bool().unwrap_or(false);
                        emit(json!({"ev": "rl_state", "on": cfg.record_rl}));
                    }
                    "backend" => {
                        let mode = v["mode"].as_str().unwrap_or("local");
                        let (bk, lo) = match mode {
                            "gemini" | "fast" => (BackendKind::Gemini, false),
                            "auto" => (BackendKind::Auto, false),
                            _ => (BackendKind::Local, true),
                        };
                        let mut next_cfg = cfg.clone();
                        next_cfg.backend = bk;
                        next_cfg.local_only = lo;
                        match engine::resolve_or_boot_backend(&next_cfg) {
                            Ok((new_res, new_srv)) => {
                                match providers::open_http_session(&new_res, next_cfg.local_only) {
                                    Ok(new_sess) => {
                                        cfg.backend = bk;
                                        cfg.local_only = lo;
                                        resolved = new_res;
                                        if new_srv.is_some() {
                                            _managed_srv = new_srv;
                                        }
                                        session = new_sess;
                                        session.warmup_cache();
                                        ov.set_status(StatusMode::Listening, &resolved.label);
                                        emit(json!({
                                            "ev": "status",
                                            "backend": resolved.label,
                                            "local": resolved.is_local,
                                            "voice": voice_listener.is_some(),
                                            "speak": cfg.speak_replies,
                                            "record_rl": cfg.record_rl,
                                            "paused": tk.is_paused(),
                                        }));
                                    }
                                    Err(e) => emit(json!({"ev": "error", "text": e})),
                                }
                            }
                            Err(e) => emit(json!({"ev": "error", "text": e})),
                        }
                    }
                    "inspect" => {
                        let hwnd_opt = v["hwnd"].as_i64().map(|h| h as isize);
                        let ask = v["text"]
                            .as_str()
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or("What is this agent doing right now? Give a brief TLDR.");
                        let mut one_cfg = cfg.clone();
                        one_cfg.inspect_hwnd = hwnd_opt;
                        spk.stop();
                        prompt!(&one_cfg, ask);
                    }
                    "send" => {
                        let text = v["text"].as_str().unwrap_or("").trim().to_string();
                        if text.is_empty() {
                            continue;
                        }
                        spk.stop();
                        if tk.is_paused() {
                            tk.resume();
                        }
                        prompt!(&cfg, &text);
                    }
                    _ => {}
                }
            }
        }
    }
    spk.stop();
    emit(json!({"ev": "bye"}));
    Ok(())
}

#[derive(Debug, PartialEq)]
enum LiveNote {
    Stop,
    /// `{"cmd":"steer","text":"use the second window"}`: a note for the task that is running.
    Steer(String),
}

/// A command meant for the task that is running, not for the queue after it.
fn live_note(v: &Value) -> Option<LiveNote> {
    match v["cmd"].as_str()? {
        "stop" | "cancel" => Some(LiveNote::Stop),
        "steer" => {
            let text = v["text"].as_str()?.trim();
            (!text.is_empty()).then(|| LiveNote::Steer(text.to_string()))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_rpc_prompt(
    cfg: &RunConfig,
    session: &mut dyn providers::VisionModelSession,
    stream: &mut ScreenStream,
    watcher: &ActivityWatcher,
    tk: &crate::takeover::TakeoverHandle,
    ov: &crate::overlay::OverlayHandle,
    spk: &crate::voice::SpeakerHandle,
    prompt: &str,
    steer_rx: &mpsc::Receiver<String>,
    hold_no_model: bool,
) -> bool {
    emit(json!({"ev": "turn_start", "prompt": prompt}));
    let mut on_ev = |ev: TaskEvent| match ev {
        TaskEvent::Status(s) => emit(json!({"ev": "status_note", "text": s})),
        TaskEvent::Token(t) => emit(json!({"ev": "token", "text": t})),
        TaskEvent::Action { text, ms, tier } => {
            emit(json!({"ev": "action", "text": text, "ms": ms, "tier": tier}));
        }
        TaskEvent::Blocked(why) => emit(json!({"ev": "blocked", "text": why})),
        TaskEvent::Reply { text, ms, tier } => {
            emit(json!({"ev": "reply", "text": text, "ms": ms, "tier": tier}));
        }
    };
    let res = engine::execute_task_events(
        cfg,
        session,
        stream,
        watcher,
        tk,
        ov,
        if cfg.speak_replies { Some(spk) } else { None },
        prompt,
        Some(steer_rx),
        0,
        false,
        &mut on_ev,
    );
    match res {
        Ok(()) => emit(json!({"ev": "done"})),
        // the caller asks for the model once more before this is said
        Err(e) if hold_no_model && e == crate::local_server::NO_MODEL => return true,
        Err(e) => emit(json!({"ev": "error", "text": e})),
    }
    false
}

/// What `ready` and `status` name while no model can be reached.
fn no_model_backend() -> providers::ResolvedBackend {
    providers::ResolvedBackend {
        kind: BackendKind::Local,
        label: "no model".into(),
        endpoint: String::new(),
        model: String::new(),
        api_key: None,
        is_local: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_and_steer_go_to_the_running_task() {
        assert_eq!(live_note(&json!({"cmd": "stop"})), Some(LiveNote::Stop));
        assert_eq!(live_note(&json!({"cmd": "cancel"})), Some(LiveNote::Stop));
        assert_eq!(
            live_note(&json!({"cmd": "steer", "text": " the second one "})),
            Some(LiveNote::Steer("the second one".into()))
        );
        assert_eq!(live_note(&json!({"cmd": "steer", "text": " "})), None);
        assert_eq!(live_note(&json!({"cmd": "send", "text": "open notepad"})), None);
    }
}

//! JSON-lines stdin/stdout IPC mode (`clippy-clappy --rpc`) for native host integrations
//! (such as Siege Vault's Tools > Clippy Clappy and Click to Do) while keeping Clippy Clappy
//! completely standalone in its own repository and binary.

use crate::capture::ScreenStream;
use crate::config::{BackendKind, RunConfig};
use crate::engine::{self, TaskEvent};
use crate::overlay::{ClappyOverlay, StatusMode};
use crate::providers::{self, VisionModelSession, lazy::LazySession};
use crate::takeover::{TakeoverEvent, TakeoverWatch};
use crate::ears::{Attention, Said, VoiceEvent, VoiceListener};
use crate::voice::Speaker;
use crate::watcher::ActivityWatcher;
use serde_json::{Value, json};
use std::io::{self, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

fn emit(v: Value) {
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{v}");
    let _ = out.flush();
}

enum RpcMsg {
    Cmd(Value),
    Voice(VoiceEvent),
    Eof,
}

pub fn run(mut cfg: RunConfig) -> Result<(), String> {
    cfg.use_composer = false;
    crate::apps::prewarm();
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
        // The host shows the status itself; what is drawn on the screen is still ours to draw.
        let all = crate::capture::monitors().iter().map(|m| m.rect).reduce(|a, b| {
            crate::capture::Rect::new(a.l.min(b.l), a.t.min(b.t), a.r.max(b.r), a.b.max(b.b))
        });
        ClappyOverlay::marks_only(all.unwrap_or(monitor.rect), monitor.scale)
    };
    let ov = overlay.handle();
    ov.set_status(StatusMode::Listening, "Ready");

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

    // The model is loaded when a command needs it ([`LazySession`]): this program answers from
    // the first line, and most commands never use one.
    let mut session = LazySession::new(cfg.clone());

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
    // `--voice` listens all day, so to its name. A program that turns the microphone on (its
    // user pressed a key to talk) gets every sentence, unless it asks for `"wake": true`.
    let mut attention = cfg.use_voice.then(Attention::default);
    if cfg.use_voice {
        voice_listener = Some(start_voice(&msg_tx));
    }

    // Read JSON-line commands from stdin on a dedicated thread. "stop" and "steer" go to the
    // running task from here: the main loop is inside that task until it ends, so a "stop"
    // it handled used to arrive only after the task had finished (and then ended the next one).
    let tx_in = msg_tx.clone();
    let steer_in = steer_tx;
    // Tasks asked for and not done yet. A note is for one of them: with none it has nobody to go
    // to, and would else wait and turn up in the next task as if it had been said there.
    let open = Arc::new(AtomicUsize::new(0));
    let open_in = open.clone();
    std::thread::Builder::new()
        .name("clappy-rpc-in".into())
        .spawn(move || {
            let stdin = io::stdin();
            for line in engine::lines_of(stdin.lock()) {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                let Ok(v) = serde_json::from_str::<Value>(t) else {
                    emit(json!({"ev": "error", "text": "not a JSON line"}));
                    continue;
                };
                if starts_task(&v) {
                    open_in.fetch_add(1, Ordering::AcqRel);
                }
                match live_note(&v) {
                    Some(LiveNote::Stop) => {
                        let _ = steer_in.send("stop".into());
                    }
                    Some(LiveNote::Steer(text)) => {
                        if open_in.load(Ordering::Acquire) > 0 {
                            let _ = steer_in.send(text);
                        } else {
                            emit(json!({"ev": "error", "text": "nothing is running to steer"}));
                        }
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
        "backend": session.label(),
        "local": cfg.local_only || session.resolved().is_none_or(|r| r.is_local),
        "voice": voice_listener.is_some(),
        "speak": cfg.speak_replies,
        "record_rl": cfg.record_rl,
    }));

    macro_rules! prompt {
        ($run_cfg:expr, $text:expr) => {{
            let run_cfg: &RunConfig = $run_cfg;
            if let Some(m) = engine::monitor_for(run_cfg) {
                stream.watch(&m);
            }
            run_rpc_prompt(run_cfg, &mut session, &mut stream, &watcher, &tk, &ov, &spk, $text, &steer_rx);
            // The last one done: a note that came too late for it is not the next one's.
            if open.fetch_sub(1, Ordering::AcqRel) == 1 {
                while steer_rx.try_recv().is_ok() {}
            }
        }};
    }

    loop {
        if tk.wants_quit() {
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
                VoiceEvent::Final(text) => {
                    let text = match attention.as_mut().map(|a| a.hear(&text, std::time::Instant::now())) {
                        None => text,
                        Some(Said::Command(c)) => c,
                        Some(Said::NameOnly) => {
                            spk.stop();
                            ov.set_caption("Listening");
                            continue;
                        }
                        Some(Said::NotToMe) => continue,
                    };
                    spk.stop();
                    ov.set_caption(&text);
                    emit(json!({"ev": "heard", "final": true, "text": text}));
                    if tk.is_paused() {
                        tk.resume();
                    }
                    open.fetch_add(1, Ordering::AcqRel);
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
                            "backend": session.label(),
                            "local": session.resolved().is_none_or(|r| r.is_local),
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
                        attention = (on && v["wake"].as_bool() == Some(true)).then(Attention::default);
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
                        let mut next = LazySession::new(next_cfg.clone());
                        match next.ensure() {
                            Ok(()) => {
                                cfg.backend = bk;
                                cfg.local_only = lo;
                                session = next;
                                ov.set_status(StatusMode::Listening, session.label());
                                emit(json!({
                                    "ev": "status",
                                    "backend": session.label(),
                                    "local": session.resolved().is_none_or(|r| r.is_local),
                                    "voice": voice_listener.is_some(),
                                    "speak": cfg.speak_replies,
                                    "record_rl": cfg.record_rl,
                                    "paused": tk.is_paused(),
                                }));
                            }
                            Err(e) => emit(json!({"ev": "error", "text": e})),
                        }
                    }
                    // Words still being typed: when they will need the model it starts loading
                    // now, so Enter finds it there.
                    "peek" => {
                        if engine::needs_model(v["text"].as_str().unwrap_or("")) {
                            session.prepare();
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
                        let mut one_cfg = cfg.clone();
                        one_cfg.pick = pick_of(&v["rect"]);
                        prompt!(&one_cfg, &text);
                    }
                    other => emit(json!({"ev": "error", "text": format!("unknown cmd {other:?}")})),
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

/// A command that becomes a task.
fn starts_task(v: &Value) -> bool {
    match v["cmd"].as_str() {
        Some("inspect") => true,
        Some("send") => v["text"].as_str().is_some_and(|t| !t.trim().is_empty()),
        _ => false,
    }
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
) {
    emit(json!({"ev": "turn_start", "prompt": prompt}));
    let mut on_ev = |ev: TaskEvent| {
        if !cfg.dry_run {
            engine::note_history(prompt, &ev);
        }
        match ev {
            TaskEvent::Status(s) => emit(json!({"ev": "status_note", "text": s})),
            TaskEvent::Token(t) => emit(json!({"ev": "token", "text": t})),
            TaskEvent::Action { text, ms, tier } => {
                emit(json!({"ev": "action", "text": text, "ms": ms, "tier": tier}));
            }
            TaskEvent::Blocked(why) => emit(json!({"ev": "blocked", "text": why})),
            TaskEvent::Reply { text, ms, tier } => {
                emit(json!({"ev": "reply", "text": text, "ms": ms, "tier": tier}));
            }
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
        Err(e) => emit(json!({"ev": "error", "text": e})),
    }
}

/// `"rect": [left, top, right, bottom]` in screen pixels: what the host's user has picked.
fn pick_of(v: &Value) -> Option<crate::capture::Rect> {
    let n: Vec<i32> = v.as_array()?.iter().filter_map(|n| i32::try_from(n.as_i64()?).ok()).collect();
    let [l, t, r, b] = n[..] else { return None };
    (r > l && b > t).then(|| crate::capture::Rect::new(l, t, r, b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pick_is_a_box_on_the_screen() {
        assert_eq!(pick_of(&json!([10, 20, 110, 60])), Some(crate::capture::Rect::new(10, 20, 110, 60)));
        for bad in [json!(null), json!([1, 2, 3]), json!([10, 20, 10, 60]), json!("x")] {
            assert_eq!(pick_of(&bad), None, "{bad}");
        }
    }

    #[test]
    fn a_line_in_another_code_page_does_not_end_the_session() {
        let sent = b"{\"cmd\":\"send\"}\r\n{\"text\":\"caf\xe9\"}\nlast".as_slice();
        let read: Vec<String> = engine::lines_of(sent).collect();
        assert_eq!(read, ["{\"cmd\":\"send\"}", "{\"text\":\"caf\u{fffd}\"}", "last"]);
    }

    #[test]
    fn only_what_becomes_a_task_can_be_steered() {
        assert!(starts_task(&json!({"cmd": "send", "text": "open notepad"})) && starts_task(&json!({"cmd": "inspect"})));
        for none in [json!({"cmd": "send", "text": " "}), json!({"cmd": "status"}), json!({"cmd": "peek", "text": "open"}), json!(1)] {
            assert!(!starts_task(&none), "{none}");
        }
    }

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

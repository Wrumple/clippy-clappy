//! JSON-lines stdin/stdout IPC mode (`clippy-clappy --rpc`) for native host integrations
//! (such as Siege Vault's Tools > Clippy Clappy and Click to Do) while keeping Clippy Clappy
//! completely standalone in its own repository and binary.

use crate::capture::ScreenStream;
use crate::config::{BackendKind, RunConfig};
use crate::engine::{self, TaskEvent};
use crate::overlay::{ClappyOverlay, StatusMode};
use crate::overview::{self, Say};
use crate::providers::claude_cli::{self, ClaudeCliSession};
use crate::providers::{self, PlanSlot, VisionModelSession, lazy::LazySession};
use crate::takeover::{TakeoverEvent, TakeoverWatch};
use crate::ears::{Attention, Said, VoiceEvent, VoiceListener};
use crate::voice::Speaker;
use crate::watcher::ActivityWatcher;
use serde_json::{Value, json};
use std::io::{self, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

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
    let (heard_tx, heard_rx) = mpsc::channel::<Value>();
    let mut link = overview::Link::default();
    // It answers one question here, "is this for the overview?", and runs only once that came up.
    let claude = ClaudeCliSession::new(cfg.escalate_model.as_deref());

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
                // The overview's answer goes to who waits for it: the main loop is inside that wait.
                if v["cmd"] == "overview_text" {
                    let _ = heard_tx.send(v);
                    continue;
                }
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
        // it can speak to the host's overview agent once told that there is one, and has Claude for it
        "overview": claude_cli::program().is_some(),
    }));

    macro_rules! prompt {
        ($run_cfg:expr, $text:expr) => {{
            let run_cfg: &RunConfig = $run_cfg;
            if let Some(m) = engine::monitor_for(run_cfg) {
                stream.watch(&m);
            }
            run_rpc_prompt(run_cfg, &mut session, &mut stream, &watcher, &tk, &ov, &spk, $text, &steer_rx);
            task_over(&open, &steer_rx);
        }};
    }
    macro_rules! overview {
        ($run_cfg:expr, $say:expr, $text:expr, $spoken:expr) => {{
            let spk = $run_cfg.speak_replies.then_some(&spk);
            if link.on {
                claude.warm_check(); // (whether the next sentence goes on with it is Claude's to say)
            }
            talk(&mut link, $say, $text, $spoken, &tk, &ov, spk, &steer_rx, &heard_rx);
            task_over(&open, &steer_rx);
        }};
    }
    // Words for the overview go to the host; anything else is a command.
    macro_rules! said {
        ($run_cfg:expr, $text:expr, $spoken:expr) => {{
            let run_cfg: &RunConfig = $run_cfg;
            let text: &str = $text;
            let mut judge = |m: &[(&str, &str)]| claude.plan_in(m, "", PlanSlot::Check)?.ok().map(|a| a == "yes");
            match link.takes(text, Instant::now(), &mut judge) {
                Some(say) => overview!(run_cfg, say, text, $spoken),
                None => prompt!(run_cfg, text),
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
                    said!(&cfg, &text, true);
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
                        let spoken = v["spoken"].as_bool().unwrap_or(false);
                        if v["to"] == "overview" {
                            // written under the overview's own answer: for it, whatever it says
                            let say = Say { project: v["project"].as_str().unwrap_or("").into(), words: text.clone() };
                            overview!(one_cfg, say, &text, spoken);
                        } else {
                            said!(&one_cfg, &text, spoken);
                        }
                    }
                    "overview" => link.on = v["on"].as_bool().unwrap_or(false),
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

/// A task is done. After the last one a note that came too late for it is not the next one's.
fn task_over(open: &AtomicUsize, steer_rx: &mpsc::Receiver<String>) {
    if open.fetch_sub(1, Ordering::AcqRel) == 1 {
        while steer_rx.try_recv().is_ok() {}
    }
}

/// The host says at once that it has the words; then the overview may take its time.
const TAKEN: Duration = Duration::from_secs(12);
/// Past this the answer is in the overview's own chat alone.
const LONGEST: Duration = Duration::from_secs(900);

/// `say` to the host's overview agent, and its answer as it writes it. "stop" ends the waiting, not
/// the overview. Nothing is done on the PC meanwhile: the mouse and the keys are the user's, and no
/// key of theirs ends it.
#[allow(clippy::too_many_arguments)]
fn talk(
    link: &mut overview::Link,
    say: Say,
    prompt: &str,
    spoken: bool,
    tk: &crate::takeover::TakeoverHandle,
    ov: &crate::overlay::OverlayHandle,
    spk: Option<&crate::voice::SpeakerHandle>,
    steer_rx: &mpsc::Receiver<String>,
    heard_rx: &mpsc::Receiver<Value>,
) {
    emit(json!({"ev": "turn_start", "prompt": prompt}));
    let t0 = Instant::now();
    let reply = |text: &str| {
        ov.set_caption(text);
        emit(json!({"ev": "reply", "text": text, "ms": t0.elapsed().as_millis() as u64, "tier": "overview"}));
        if let Some(s) = spk {
            s.speak(text);
        }
        emit(json!({"ev": "done"}));
    };
    let fail = |why: &str| {
        ov.set_caption(why);
        emit(json!({"ev": "error", "text": why}));
    };
    if claude_cli::program().is_none() {
        return fail(overview::NEEDS_CLAUDE);
    }
    if !link.on {
        return fail(overview::NO_LINK);
    }
    if say.words.trim().is_empty() {
        link.asks_what(&say.project, Instant::now());
        return reply(overview::WHAT);
    }
    crate::history::note("(to the overview)", "overview", "");
    while heard_rx.try_recv().is_ok() {} // (of a talk that was stopped)
    let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis());
    let id = format!("clippy-{at:x}");
    ov.set_status(StatusMode::Acting, "Overview");
    emit(json!({"ev": "overview_say", "id": id, "project": say.project, "text": say.words, "spoken": spoken}));
    let mut stop = || tk.wants_quit() || steer_rx.try_iter().any(|n| n == "stop");
    let came = wait_for(&id, t0, &mut stop, heard_rx, &mut |new| emit(json!({"ev": "token", "text": new})));
    ov.set_status(StatusMode::Listening, "Ready");
    match came {
        Came::Answer { project, text } => {
            link.answered(&project, &text, Instant::now());
            reply(&text);
        }
        Came::Failed(why) => fail(&why),
        Came::Stopped => emit(json!({"ev": "done"})),
    }
}

#[derive(Debug, PartialEq)]
enum Came {
    Answer { project: String, text: String },
    Failed(String),
    Stopped,
}

/// The host's `overview_text` lines about `id`, until one is `done` or an `error`. `text` in a line is
/// all of the answer so far; `show` gets what is new of it.
fn wait_for(id: &str, t0: Instant, stop: &mut dyn FnMut() -> bool, heard: &mpsc::Receiver<Value>, show: &mut dyn FnMut(&str)) -> Came {
    let (mut taken, mut shown) = (false, String::new());
    loop {
        if stop() {
            return Came::Stopped;
        }
        if t0.elapsed() > if taken { LONGEST } else { TAKEN } {
            return Came::Failed(if taken { overview::STILL } else { overview::NO_ANSWER }.into());
        }
        let line = match heard.recv_timeout(Duration::from_millis(60)) {
            Ok(v) if v["id"] == id => v,
            Ok(_) | Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => return Came::Stopped,
        };
        taken = true;
        if let Some(why) = line["error"].as_str().filter(|w| !w.is_empty()) {
            return Came::Failed(why.into());
        }
        let text = line["text"].as_str().unwrap_or("");
        if line["done"] == true {
            return Came::Answer { project: line["project"].as_str().unwrap_or("").into(), text: text.into() };
        }
        if let Some(new) = overview::grown(&shown, text).filter(|n| !n.is_empty()) {
            show(new);
            shown = text.into();
        }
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

    /// `lines` from the host, waited for as `c1`: what came, and what was shown on the way.
    fn waited(lines: &[Value], stop: bool) -> (Came, Vec<String>) {
        let (tx, rx) = mpsc::channel();
        for l in lines {
            tx.send(l.clone()).unwrap();
        }
        drop(tx);
        let mut shown = Vec::new();
        let came = wait_for("c1", Instant::now(), &mut || stop, &rx, &mut |t| shown.push(t.into()));
        (came, shown)
    }

    #[test]
    fn an_overviews_answer_is_shown_as_it_grows_and_kept_whole() {
        let whole = "Two are at work.\nOne asks you something.";
        let (came, shown) = waited(
            &[
                json!({"id": "old", "text": "of a talk before", "done": true}),
                json!({"id": "c1", "text": "", "project": "content"}),
                json!({"id": "c1", "text": "Two are"}),
                json!({"id": "c1", "text": "Two are at work."}),
                json!({"id": "c1", "text": whole, "project": "content", "done": true}),
            ],
            false,
        );
        assert_eq!(came, Came::Answer { project: "content".into(), text: whole.into() });
        assert_eq!(shown, ["Two are", " at work."]);
    }

    #[test]
    fn a_talk_that_fails_says_why_and_a_stop_ends_the_wait() {
        let locked = json!({"id": "c1", "error": "This PC is locked out."});
        assert_eq!(waited(&[locked], false).0, Came::Failed("This PC is locked out.".into()));
        assert_eq!(waited(&[], true).0, Came::Stopped);
        assert_eq!(waited(&[], false).0, Came::Stopped, "the host is gone");
        let (_tx, rx) = mpsc::channel();
        let long_ago = Instant::now().checked_sub(TAKEN + Duration::from_secs(1)).unwrap();
        assert_eq!(wait_for("c1", long_ago, &mut || false, &rx, &mut |_| {}), Came::Failed(overview::NO_ANSWER.into()), "nobody took it");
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

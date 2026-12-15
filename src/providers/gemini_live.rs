//! Real-time bidirectional Gemini Live WebSocket engine (`gemini-4-live` / `gemini-3.8-live`):
//! - Full-duplex audio (16 kHz WASAPI mic + 24 kHz WASAPI speaker with instant barge-in)
//! - Persistent WGC screen streaming with Condvar instant post-action frame burst
//! - `sessionResumption` + `goAway` automatic reconnect
//! - Live captions + overlay pill + Raw Input takeover + `--once` support.

use crate::audio::{LiveMic, LiveSpeaker, SPEAKER_RATE};
use crate::capture::{FramePoll, ScreenStream, monitors};
use crate::config::RunConfig;
use crate::overlay::{ClappyOverlay, OverlayHandle, StatusMode};
use crate::providers::ResolvedBackend;
use crate::takeover::{TakeoverEvent, TakeoverWatch};
use crate::tools::{SYSTEM_PROMPT, execute_tool, gemini_function_declarations};
use crate::transport::{WsClient, WsMessage, WsSender};
use base64::Engine;
use serde_json::{Value, json};
use std::io::BufRead;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

pub const GEMINI_LIVE_WS_BASE: &str =
    "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";

fn full_model_name(model: &str) -> String {
    if model.starts_with("models/") {
        model.to_string()
    } else {
        format!("models/{model}")
    }
}

fn setup_message(model: &str, voice_name: &str, resumption_handle: Option<&str>) -> Value {
    let mut resumption = json!({});
    if let Some(h) = resumption_handle
        && !h.is_empty()
    {
        resumption["handle"] = json!(h);
    }
    json!({
        "setup": {
            "model": full_model_name(model),
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {
                            "voiceName": voice_name
                        }
                    }
                }
            },
            "outputAudioTranscription": {},
            "sessionResumption": resumption,
            "systemInstruction": {
                "parts": [{"text": SYSTEM_PROMPT}]
            },
            "tools": [{
                "functionDeclarations": gemini_function_declarations()
            }]
        }
    })
}

fn send_jpeg_frame(tx: &WsSender, jpeg: &[u8]) {
    let b64 = base64::engine::general_purpose::STANDARD.encode(jpeg);
    let msg = json!({
        "realtimeInput": {
            "video": {
                "mimeType": "image/jpeg",
                "data": b64
            }
        }
    });
    let _ = tx.try_send_text(&msg.to_string());
}

fn send_pcm_audio(tx: &WsSender, pcm: &[u8]) {
    let b64 = base64::engine::general_purpose::STANDARD.encode(pcm);
    let msg = json!({
        "realtimeInput": {
            "audio": {
                "mimeType": "audio/pcm;rate=16000",
                "data": b64
            }
        }
    });
    let _ = tx.try_send_text(&msg.to_string());
}

fn send_user_text(tx: &WsSender, text: &str) -> Result<(), String> {
    let msg = json!({
        "clientContent": {
            "turns": [{
                "role": "user",
                "parts": [{"text": text}]
            }],
            "turnComplete": true
        }
    });
    tx.send_text(&msg.to_string())
}

fn send_tool_responses(tx: &WsSender, responses: Vec<Value>) -> Result<(), String> {
    let msg = json!({
        "toolResponse": {
            "functionResponses": responses
        }
    });
    tx.send_text(&msg.to_string())
}

fn ws_msg_to_text(msg: WsMessage) -> Option<String> {
    match msg {
        WsMessage::Text(s) => Some(s),
        WsMessage::Binary(b) => String::from_utf8(b).ok(),
        WsMessage::Closed(_) => None,
    }
}

/// Fast WebSocket handshake + live frame + single prompt smoke check for `--smoke-test`.
pub fn smoke_check(
    api_key: &str,
    model: &str,
    jpeg: &[u8],
    local_only: bool,
) -> Result<(u128, String), String> {
    let url = format!("{GEMINI_LIVE_WS_BASE}?key={api_key}");
    let t0 = Instant::now();
    let mut ws = WsClient::connect(&url, &[], local_only)?;
    let tx = ws.sender();
    tx.send_text(&setup_message(model, "Puck", None).to_string())?;

    let setup_ms;
    let deadline = Instant::now() + Duration::from_secs(12);
    loop {
        if Instant::now() > deadline {
            return Err("timeout waiting for Gemini Live setupComplete".into());
        }
        match ws.recv_timeout(Duration::from_millis(80)) {
            Ok(WsMessage::Closed(why)) => {
                return Err(format!("closed during setup: {}", why.unwrap_or_default()));
            }
            Ok(msg) => {
                if let Some(raw) = ws_msg_to_text(msg)
                    && let Ok(v) = serde_json::from_str::<Value>(&raw)
                    && v.get("setupComplete").is_some()
                {
                    setup_ms = t0.elapsed().as_millis();
                    break;
                }
            }
            Err(_) => {}
        }
    }

    send_jpeg_frame(&tx, jpeg);
    send_user_text(
        &tx,
        "In 5 words or fewer, name the main app visible on screen.",
    )?;

    let mut transcript = String::new();
    let reply_deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < reply_deadline {
        match ws.recv_timeout(Duration::from_millis(80)) {
            Ok(WsMessage::Closed(why)) => {
                if !transcript.is_empty() {
                    break;
                }
                return Err(format!("closed: {}", why.unwrap_or_default()));
            }
            Ok(msg) => {
                let Some(raw) = ws_msg_to_text(msg) else {
                    continue;
                };
                let Ok(v) = serde_json::from_str::<Value>(&raw) else {
                    continue;
                };
                if let Some(sc) = v.get("serverContent") {
                    if let Some(t) = sc["outputTranscription"]["text"].as_str() {
                        transcript.push_str(t);
                    }
                    if let Some(parts) = sc["modelTurn"]["parts"].as_array() {
                        for p in parts {
                            if let Some(t) = p["text"].as_str() {
                                transcript.push_str(t);
                            }
                        }
                    }
                    if sc["turnComplete"].as_bool() == Some(true) {
                        break;
                    }
                }
            }
            Err(_) => {}
        }
    }
    ws.close();
    Ok((setup_ms, transcript.trim().to_string()))
}

/// Run a full interactive real-time Gemini Live voice + vision + desktop control session.
pub fn run_live_session(cfg: &RunConfig, resolved: &ResolvedBackend) -> Result<(), String> {
    let api_key = resolved
        .api_key
        .as_deref()
        .ok_or("GEMINI_API_KEY missing")?;

    let mons = monitors();
    let monitor = mons
        .get(cfg.monitor_index)
        .or_else(|| mons.first())
        .cloned()
        .ok_or("no monitors found")?;

    let overlay = if cfg.use_overlay {
        ClappyOverlay::start(monitor.rect, monitor.scale)
    } else {
        ClappyOverlay::disabled()
    };
    let ov: OverlayHandle = overlay.handle();
    ov.set_status(StatusMode::Connecting, &resolved.label);

    let takeover = TakeoverWatch::start()?;
    let tk = takeover.handle();
    let ov_cb = ov.clone();
    tk.set_callback(move |ev| match ev {
        TakeoverEvent::Paused(why) => {
            eprintln!("[takeover] paused: {why} (type 'resume' or speak to continue)");
            ov_cb.set_status(StatusMode::Paused, why);
        }
        TakeoverEvent::Killed(why) => {
            eprintln!("[takeover] KILLED: {why}");
            ov_cb.set_status(StatusMode::Stopped, why);
        }
        TakeoverEvent::None => {}
    });

    // Optional WASAPI voice I/O (graceful fallback to live captions if audio endpoint is unavailable).
    let speaker = if cfg.voice {
        match LiveSpeaker::open(SPEAKER_RATE) {
            Ok(s) => {
                eprintln!("[audio] speaker ready ({} Hz mix)", s.mix_rate());
                Some(Arc::new(s))
            }
            Err(e) => {
                eprintln!("[audio] speaker unavailable ({e}); using live captions");
                None
            }
        }
    } else {
        None
    };

    let mut mic = if cfg.voice {
        match LiveMic::open() {
            Ok(m) => {
                eprintln!("[audio] mic ready (16 kHz mono)");
                Some(m)
            }
            Err(e) => {
                eprintln!("[audio] mic unavailable ({e}); text stdin active");
                None
            }
        }
    } else {
        None
    };

    // Stdin steering thread for interactive text commands (unless `--once`).
    let (stdin_tx, stdin_rx) = mpsc::channel::<String>();
    if !cfg.once {
        std::thread::Builder::new()
            .name("clappy-stdin".into())
            .spawn(move || {
                let stdin = std::io::stdin();
                for line in stdin.lock().lines().map_while(Result::ok) {
                    if stdin_tx.send(line).is_err() {
                        break;
                    }
                }
            })
            .ok();
    }

    let url = format!("{GEMINI_LIVE_WS_BASE}?key={api_key}");
    let mut resume_handle: Option<String> = None;
    let mut prompt_sent = false;

    'reconnect: loop {
        if tk.is_killed() {
            break;
        }
        let mut ws = WsClient::connect(&url, &[], cfg.local_only)?;
        let ws_tx = ws.sender();
        ws_tx.send_text(
            &setup_message(&resolved.model, &cfg.voice_name, resume_handle.as_deref()).to_string(),
        )?;

        // Wait for setupComplete
        let setup_t0 = Instant::now();
        let setup_deadline = Instant::now() + Duration::from_secs(12);
        loop {
            if tk.is_killed() {
                break 'reconnect;
            }
            if Instant::now() > setup_deadline {
                return Err("Gemini Live setup timed out".into());
            }
            match ws.recv_timeout(Duration::from_millis(50)) {
                Ok(WsMessage::Closed(why)) => {
                    return Err(format!("Gemini Live closed during setup: {}", why.unwrap_or_default()));
                }
                Ok(msg) => {
                    if let Some(raw) = ws_msg_to_text(msg)
                        && let Ok(v) = serde_json::from_str::<Value>(&raw)
                        && v.get("setupComplete").is_some()
                    {
                        eprintln!(
                            "[live] connected to {} in {} ms ({}x{} @ {}% DPI)",
                            resolved.label,
                            setup_t0.elapsed().as_millis(),
                            monitor.rect.w(),
                            monitor.rect.h(),
                            monitor.scale,
                        );
                        ov.set_status(StatusMode::Listening, &resolved.model);
                        break;
                    }
                }
                Err(_) => {}
            }
        }

        // Background screen streamer owns its own COM-initialized ScreenStream + Condvar post-action burst.
        let stop_workers = Arc::new(AtomicBool::new(false));
        let burst_pair = Arc::new((Mutex::new(true), Condvar::new()));
        let frame_interval = Duration::from_millis((1000 / cfg.max_fps.max(1)) as u64);

        let stream_stop = stop_workers.clone();
        let stream_burst = burst_pair.clone();
        let stream_tx = ws_tx.clone();
        let mon_idx = cfg.monitor_index;
        let max_edge = cfg.max_edge;
        let jpeg_q = cfg.jpeg_quality;
        let extra_priv = cfg.extra_private.clone();
        let stream_thread = std::thread::Builder::new()
            .name("clappy-stream".into())
            .spawn(move || {
                crate::capture::process_setup();
                let Ok(mut s) = ScreenStream::open(mon_idx, max_edge, jpeg_q, extra_priv) else {
                    return;
                };
                let (lock, cv) = &*stream_burst;
                while !stream_stop.load(Ordering::Acquire) {
                    let forced = {
                        let mut flag = lock.lock().unwrap();
                        if !*flag {
                            let (g, _) = cv.wait_timeout(flag, frame_interval).unwrap();
                            flag = g;
                        }
                        let was = *flag;
                        *flag = false;
                        was
                    };
                    if stream_stop.load(Ordering::Acquire) {
                        break;
                    }
                    if let Ok(FramePoll::Frame(f)) = s.next_frame(forced) {
                        send_jpeg_frame(&stream_tx, &f.jpeg);
                    }
                }
            })
            .map_err(|e| format!("stream thread: {e}"))?;

        if !prompt_sent && let Some(p) = &cfg.initial_prompt {
            // Brief wait so the very first WGC frame lands ahead of the prompt.
            std::thread::sleep(Duration::from_millis(80));
            let _ = send_user_text(&ws_tx, p);
            prompt_sent = true;
        }

        // Background mic streamer
        let mic_thread = mic.take().and_then(|m| {
            let stop_m = stop_workers.clone();
            let tx_m = ws_tx.clone();
            let ov_m = ov.clone();
            std::thread::Builder::new()
                .name("clappy-mic-tx".into())
                .spawn(move || {
                    while !stop_m.load(Ordering::Acquire) {
                        match m.recv_timeout(Duration::from_millis(50)) {
                            Ok(pcm) => {
                                ov_m.set_audio_level(m.level());
                                send_pcm_audio(&tx_m, &pcm);
                            }
                            Err(mpsc::RecvTimeoutError::Timeout) => {}
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }
                    m
                })
                .ok()
        });

        let mut caption_buf = String::new();
        let mut need_reconnect = false;
        let mut once_saw_reply = false;

        loop {
            if tk.is_killed() {
                break;
            }
            while let Ok(line) = stdin_rx.try_recv() {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                if t.eq_ignore_ascii_case("quit") || t.eq_ignore_ascii_case("exit") {
                    tk.kill("user quit");
                    break;
                }
                if t.eq_ignore_ascii_case("resume") {
                    tk.resume();
                    ov.set_status(StatusMode::Listening, &resolved.model);
                    eprintln!("[takeover] resumed");
                    continue;
                }
                if t.eq_ignore_ascii_case("pause") {
                    tk.pause("manual pause");
                    ov.set_status(StatusMode::Paused, "Paused");
                    continue;
                }
                if t.eq_ignore_ascii_case("clear") {
                    ov.clear();
                    continue;
                }
                if let Some(sp) = &speaker {
                    sp.flush();
                }
                let _ = send_user_text(&ws_tx, t);
            }

            match ws.recv_timeout(Duration::from_millis(35)) {
                Ok(WsMessage::Closed(why)) => {
                    eprintln!("[live] disconnected: {}", why.unwrap_or_else(|| "clean".into()));
                    need_reconnect = !cfg.once && !tk.is_killed() && resume_handle.is_some();
                    break;
                }
                Ok(msg) => {
                    let Some(raw) = ws_msg_to_text(msg) else {
                        continue;
                    };
                    let Ok(v) = serde_json::from_str::<Value>(&raw) else {
                        continue;
                    };
                    if let Some(h) = v["sessionResumptionUpdate"]["newHandle"].as_str()
                        && !h.is_empty()
                    {
                        resume_handle = Some(h.to_string());
                    }
                    if v.get("goAway").is_some() {
                        eprintln!("[live] server requested reconnect (goAway)");
                        need_reconnect = true;
                        break;
                    }
                    if let Some(sc) = v.get("serverContent") {
                        if sc["interrupted"].as_bool() == Some(true)
                            && let Some(sp) = &speaker
                        {
                            sp.flush();
                        }
                        if let Some(parts) = sc["modelTurn"]["parts"].as_array() {
                            for p in parts {
                                if let Some(b64) = p["inlineData"]["data"].as_str()
                                    && let Some(sp) = &speaker
                                    && let Ok(pcm) = base64::engine::general_purpose::STANDARD.decode(b64)
                                {
                                    sp.push_s16le(&pcm);
                                }
                                if let Some(txt) = p["text"].as_str() {
                                    print!("{txt}");
                                    caption_buf.push_str(txt);
                                    ov.set_caption(caption_buf.chars().rev().take(72).collect::<String>().chars().rev().collect::<String>());
                                    once_saw_reply = true;
                                }
                            }
                        }
                        if let Some(txt) = sc["outputTranscription"]["text"].as_str() {
                            print!("{txt}");
                            caption_buf.push_str(txt);
                            ov.set_caption(caption_buf.chars().rev().take(72).collect::<String>().chars().rev().collect::<String>());
                            once_saw_reply = true;
                        }
                        if sc["turnComplete"].as_bool() == Some(true) {
                            if !caption_buf.is_empty() {
                                println!();
                                caption_buf.clear();
                            }
                            if cfg.once && once_saw_reply {
                                break;
                            }
                        }
                    }

                    if let Some(calls) = v["toolCall"]["functionCalls"].as_array() {
                        let mut responses = Vec::with_capacity(calls.len());
                        let mut mutated = false;
                        let mut finished = false;
                        for fc in calls {
                            let id = fc["id"].as_str().unwrap_or("call").to_string();
                            let name = fc["name"].as_str().unwrap_or("");
                            let args = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                            eprintln!("[tool] {name}");
                            let out = execute_tool(
                                name,
                                &args,
                                monitor.rect,
                                cfg.speed,
                                &tk,
                                &ov,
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
                            responses.push(json!({
                                "id": id,
                                "name": name,
                                "response": out.result
                            }));
                        }
                        if mutated {
                            std::thread::sleep(Duration::from_millis(60));
                            let (lock, cv) = &*burst_pair;
                            if let Ok(mut flag) = lock.lock() {
                                *flag = true;
                                cv.notify_one();
                            }
                        }
                        let _ = send_tool_responses(&ws_tx, responses);
                        if cfg.once && finished {
                            break;
                        }
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }

        stop_workers.store(true, Ordering::Release);
        {
            let (lock, cv) = &*burst_pair;
            if let Ok(mut f) = lock.lock() {
                *f = true;
                cv.notify_all();
            }
        }
        let _ = stream_thread.join();
        if let Some(t) = mic_thread {
            mic = t.join().ok();
        }
        ws.close();

        if !need_reconnect {
            break 'reconnect;
        }
        std::thread::sleep(Duration::from_millis(400));
    }

    Ok(())
}

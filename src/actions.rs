//! Ultra-fast batched micro-action executor with per-step Raw Input takeover checks, privacy
//! firewall, spend/destructive confirmation gate, and pixel-exact `click_text`.

use crate::capture::{Rect, is_fullscreen_game, is_session_locked};
use crate::config::Speed;
use crate::gate;
use crate::ground;
use crate::privacy::PrivacyGuard;
use crate::takeover::TakeoverHandle;
use serde_json::Value;
use std::os::windows::process::CommandExt;
use std::time::Duration;
use windows::Win32::Foundation::POINT;
use windows::Win32::UI::Input::KeyboardAndMouse::*;
use windows::Win32::UI::WindowsAndMessaging::{
    GetCursorPos, GetForegroundWindow, GetSystemMetrics, SM_SWAPBUTTON, SW_RESTORE,
    SetCursorPos, SetForegroundWindow, ShowWindow, IsIconic,
};

#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    Click {
        x: i32,
        y: i32,
        button: String,
        count: u32,
        normalized: bool,
    },
    ClickText {
        window: Option<String>,
        text: String,
        count: u32,
    },
    Move {
        x: i32,
        y: i32,
        normalized: bool,
    },
    Drag {
        from_x: Option<i32>,
        from_y: Option<i32>,
        to_x: i32,
        to_y: i32,
        button: String,
        normalized: bool,
    },
    Scroll {
        x: i32,
        y: i32,
        dy: i32,
        dx: i32,
        normalized: bool,
    },
    Type {
        text: String,
    },
    Keys {
        combo: String,
    },
    Wait {
        ms: u64,
    },
    WaitFor {
        text: String,
        timeout_ms: u64,
    },
    Focus {
        window: String,
    },
    OpenApp {
        target: String,
    },
}

pub fn resolve_point(x: i32, y: i32, normalized: bool, monitor: Rect) -> (i32, i32) {
    if !normalized {
        return (x, y);
    }
    let nx = x.clamp(0, 1000) as f64 / 1000.0;
    let ny = y.clamp(0, 1000) as f64 / 1000.0;
    let px = monitor.l + (nx * (monitor.w().max(1) - 1) as f64).round() as i32;
    let py = monitor.t + (ny * (monitor.h().max(1) - 1) as f64).round() as i32;
    (px, py)
}

pub fn parse_actions(v: &Value) -> Result<Vec<Action>, String> {
    let arr = v.as_array().ok_or("actions must be a JSON array")?;
    if arr.len() > 24 {
        return Err("at most 24 actions per batch".into());
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let kind = item
            .get("kind")
            .or_else(|| item.get("action"))
            .or_else(|| item.get("type"))
            .and_then(Value::as_str)
            .ok_or_else(|| format!("action #{idx} missing kind"))?
            .to_ascii_lowercase();
        let norm = item.get("normalized").and_then(Value::as_bool).unwrap_or(true);
        let i_of = |k: &str| -> Result<i32, String> {
            item.get(k)
                .and_then(Value::as_i64)
                .map(|n| n as i32)
                .ok_or_else(|| format!("action #{idx} ({kind}) missing integer {k}"))
        };
        let act = match kind.as_str() {
            "click" | "double_click" | "right_click" => {
                let button = if kind == "right_click" {
                    "right".to_string()
                } else {
                    item.get("button")
                        .and_then(Value::as_str)
                        .unwrap_or("left")
                        .to_string()
                };
                let count = if kind == "double_click" {
                    2
                } else {
                    item.get("count").and_then(Value::as_u64).unwrap_or(1) as u32
                };
                Action::Click {
                    x: i_of("x")?,
                    y: i_of("y")?,
                    button,
                    count,
                    normalized: norm,
                }
            }
            "click_text" | "click_label" | "uia_click" => {
                let text = item
                    .get("text")
                    .or_else(|| item.get("name"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("action #{idx} ({kind}) missing text/name"))?
                    .to_string();
                let count = item.get("count").and_then(Value::as_u64).unwrap_or(1) as u32;
                Action::ClickText {
                    window: item.get("window").and_then(Value::as_str).map(str::to_string),
                    text,
                    count,
                }
            }
            "move" => Action::Move {
                x: i_of("x")?,
                y: i_of("y")?,
                normalized: norm,
            },
            "drag" => Action::Drag {
                from_x: item.get("from_x").and_then(Value::as_i64).map(|n| n as i32),
                from_y: item.get("from_y").and_then(Value::as_i64).map(|n| n as i32),
                to_x: i_of("to_x")?,
                to_y: i_of("to_y")?,
                button: item
                    .get("button")
                    .and_then(Value::as_str)
                    .unwrap_or("left")
                    .to_string(),
                normalized: norm,
            },
            "scroll" => Action::Scroll {
                x: item.get("x").and_then(Value::as_i64).unwrap_or(500) as i32,
                y: item.get("y").and_then(Value::as_i64).unwrap_or(500) as i32,
                dy: item.get("dy").and_then(Value::as_i64).unwrap_or(0) as i32,
                dx: item.get("dx").and_then(Value::as_i64).unwrap_or(0) as i32,
                normalized: norm,
            },
            "type" | "type_text" => {
                let text = item
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("action #{idx} (type) missing text"))?
                    .to_string();
                Action::Type { text }
            }
            "keys" | "key" | "hotkey" | "press" => {
                let combo = item
                    .get("combo")
                    .or_else(|| item.get("keys"))
                    .or_else(|| item.get("key"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("action #{idx} (keys) missing combo"))?
                    .to_string();
                Action::Keys { combo }
            }
            "wait" | "sleep" => Action::Wait {
                ms: item
                    .get("ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(150)
                    .min(5_000),
            },
            "wait_for" | "wait_until" => {
                let text = item
                    .get("text")
                    .or_else(|| item.get("window"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("action #{idx} (wait_for) missing text"))?
                    .to_string();
                let timeout_ms = item
                    .get("timeout_ms")
                    .or_else(|| item.get("ms"))
                    .and_then(Value::as_u64)
                    .unwrap_or(4_000)
                    .clamp(200, 15_000);
                Action::WaitFor { text, timeout_ms }
            }
            "focus" | "focus_window" => {
                let window = item
                    .get("window")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("action #{idx} (focus) missing window"))?
                    .to_string();
                Action::Focus { window }
            }
            "open" | "open_app" | "launch" => {
                let target = item
                    .get("target")
                    .or_else(|| item.get("app"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("action #{idx} (open_app) missing target"))?
                    .to_string();
                Action::OpenApp { target }
            }
            other => return Err(format!("unknown action kind {other:?}")),
        };
        out.push(act);
    }
    Ok(out)
}

pub trait ActionHooks {
    fn before_point(&mut self, _x: i32, _y: i32, _label: &str) {}
    fn before_drag(&mut self, _from: (i32, i32), _to: (i32, i32)) {}
    fn status(&mut self, _text: &str) {}
}

pub struct NoHooks;
impl ActionHooks for NoHooks {}

#[derive(Clone, Debug)]
pub struct BatchOutcome {
    pub completed: usize,
    pub total: usize,
    pub stopped: Option<String>,
    pub log: Vec<String>,
}

const EXTENDED: &[u16] = &[
    0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B, 0x5C, 0xA3, 0xA5, 0x6F, 0x90,
];

fn vk_of(name: &str) -> Option<u16> {
    let n = name.trim().to_ascii_lowercase();
    let v = match n.as_str() {
        "ctrl" | "control" => 0x11,
        "shift" => 0x10,
        "alt" | "menu" => 0x12,
        "win" | "windows" | "meta" | "super" | "cmd" => 0x5B,
        "enter" | "return" => 0x0D,
        "tab" => 0x09,
        "esc" | "escape" => 0x1B,
        "space" => 0x20,
        "backspace" | "back" => 0x08,
        "delete" | "del" => 0x2E,
        "insert" | "ins" => 0x2D,
        "home" => 0x24,
        "end" => 0x23,
        "pageup" | "pgup" => 0x21,
        "pagedown" | "pgdn" => 0x22,
        "up" => 0x26,
        "down" => 0x28,
        "left" => 0x25,
        "right" => 0x27,
        "plus" => 0xBB,
        "minus" => 0xBD,
        _ => {
            if let Some(f) = n
                .strip_prefix('f')
                .and_then(|d| d.parse::<u16>().ok())
                .filter(|d| (1..=24).contains(d))
            {
                return Some(0x6F + f);
            }
            let mut cs = n.chars();
            let (Some(c), None) = (cs.next(), cs.next()) else {
                return None;
            };
            if c.is_ascii_alphanumeric() {
                return Some(c.to_ascii_uppercase() as u16);
            }
            let r = unsafe { VkKeyScanW(c as u16) };
            if r == -1 {
                return None;
            }
            (r as u16) & 0xFF
        }
    };
    Some(v)
}

fn send_inputs(inputs: &[INPUT]) -> Result<(), String> {
    let n = unsafe { SendInput(inputs, size_of::<INPUT>() as i32) };
    if n as usize != inputs.len() {
        return Err("SendInput blocked (elevated window / UIPI or locked session)".into());
    }
    Ok(())
}

fn mouse_in(flags: MOUSE_EVENT_FLAGS, data: i32) -> INPUT {
    INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dwFlags: flags,
                mouseData: data as u32,
                ..Default::default()
            },
        },
    }
}

fn key_in(vk: VIRTUAL_KEY, up: bool) -> INPUT {
    let mut flags = if up { KEYEVENTF_KEYUP } else { KEYBD_EVENT_FLAGS(0) };
    if EXTENDED.contains(&vk.0) {
        flags |= KEYEVENTF_EXTENDEDKEY;
    }
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: vk,
                dwFlags: flags,
                ..Default::default()
            },
        },
    }
}

fn unicode_in(u: u16, up: bool) -> INPUT {
    let flags = KEYEVENTF_UNICODE | if up { KEYEVENTF_KEYUP } else { KEYBD_EVENT_FLAGS(0) };
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wScan: u,
                dwFlags: flags,
                ..Default::default()
            },
        },
    }
}

fn mouse_buttons(which: &str) -> Result<(MOUSE_EVENT_FLAGS, MOUSE_EVENT_FLAGS), String> {
    let swapped = unsafe { GetSystemMetrics(SM_SWAPBUTTON) } != 0;
    let (l, r) = (
        (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
        (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
    );
    Ok(match which {
        "left" | "primary" | "" => if swapped { r } else { l },
        "right" | "secondary" => if swapped { l } else { r },
        "middle" => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEDOWN | MOUSEEVENTF_MIDDLEUP),
        other => return Err(format!("unknown mouse button {other:?}")),
    })
}

fn cursor_pos() -> (i32, i32) {
    let mut pt = POINT::default();
    let _ = unsafe { GetCursorPos(&mut pt) };
    (pt.x, pt.y)
}

fn glide_to(x: i32, y: i32, speed: Speed, takeover: &TakeoverHandle) -> Result<(), String> {
    let steps = speed.glide_steps();
    if steps <= 1 {
        return unsafe { SetCursorPos(x, y) }.map_err(|e| e.message());
    }
    let (sx, sy) = cursor_pos();
    for i in 1..=steps {
        if takeover.is_killed() || takeover.is_paused() {
            return Err("paused by user takeover".into());
        }
        let cx = sx + (x - sx) * i / steps;
        let cy = sy + (y - sy) * i / steps;
        unsafe { SetCursorPos(cx, cy) }.map_err(|e| e.message())?;
        std::thread::sleep(Duration::from_millis(7));
    }
    Ok(())
}

fn do_click(x: i32, y: i32, button: &str, count: u32, speed: Speed, takeover: &TakeoverHandle) -> Result<(), String> {
    let (down, up) = mouse_buttons(button)?;
    glide_to(x, y, speed, takeover)?;
    std::thread::sleep(Duration::from_millis(8));
    for i in 0..count.clamp(1, 3) {
        send_inputs(&[mouse_in(down, 0), mouse_in(up, 0)])?;
        if i + 1 < count {
            std::thread::sleep(Duration::from_millis(35));
        }
    }
    Ok(())
}

fn do_type(text: &str) -> Result<(), String> {
    let mut ins = Vec::with_capacity(text.len() * 4);
    for ch in text.chars() {
        match ch {
            '\n' => {
                ins.push(key_in(VK_RETURN, false));
                ins.push(key_in(VK_RETURN, true));
            }
            '\r' => {}
            '\t' => {
                ins.push(key_in(VK_TAB, false));
                ins.push(key_in(VK_TAB, true));
            }
            c if c.is_ascii() && (c as u32) >= 0x20 && (c as u32) <= 0x7E => {
                // Use real VK keycodes for printable ASCII so Calculator, terminals, and games
                // that ignore KEYEVENTF_UNICODE receive every character cleanly (OpenDive trick).
                let scanned = unsafe { VkKeyScanW(c as u16) };
                let shift_state = (scanned >> 8) & 0xFF;
                let vk = (scanned as u16) & 0xFF;
                if scanned != -1 && (shift_state == 0 || shift_state == 1) && vk != 0 {
                    let need_shift = shift_state == 1;
                    if need_shift {
                        ins.push(key_in(VK_SHIFT, false));
                    }
                    ins.push(key_in(VIRTUAL_KEY(vk), false));
                    ins.push(key_in(VIRTUAL_KEY(vk), true));
                    if need_shift {
                        ins.push(key_in(VK_SHIFT, true));
                    }
                } else {
                    ins.push(unicode_in(c as u16, false));
                    ins.push(unicode_in(c as u16, true));
                }
            }
            _ => {
                let mut buf = [0u16; 2];
                for &mut u in ch.encode_utf16(&mut buf) {
                    ins.push(unicode_in(u, false));
                    ins.push(unicode_in(u, true));
                }
            }
        }
    }
    for chunk in ins.chunks(200) {
        send_inputs(chunk)?;
        std::thread::sleep(Duration::from_millis(4));
    }
    Ok(())
}

fn do_keys(combo: &str) -> Result<(), String> {
    let c = combo.trim();
    let parts: Vec<&str> = if c == "+" {
        vec!["plus"]
    } else {
        c.split('+').filter(|p| !p.is_empty()).collect()
    };
    if parts.is_empty() {
        return Err("empty key combo".into());
    }
    let vks: Result<Vec<u16>, String> = parts
        .iter()
        .map(|p| vk_of(p).ok_or_else(|| format!("unknown key {p:?}")))
        .collect();
    let vks = vks?;
    let mut ins: Vec<INPUT> = vks.iter().map(|&v| key_in(VIRTUAL_KEY(v), false)).collect();
    ins.extend(vks.iter().rev().map(|&v| key_in(VIRTUAL_KEY(v), true)));
    send_inputs(&ins)
}

pub fn run_batch(
    actions: &[Action],
    monitor: Rect,
    speed: Speed,
    takeover: &TakeoverHandle,
    extra_private: &[String],
    dry_run: bool,
    hooks: &mut dyn ActionHooks,
) -> BatchOutcome {
    let mut completed = 0usize;
    let mut log = Vec::with_capacity(actions.len());
    let mut priv_guard = PrivacyGuard::new(extra_private.to_vec());

    takeover.set_armed(true);
    let _disarm = DisarmGuard(takeover.clone());

    for (idx, act) in actions.iter().enumerate() {
        if takeover.is_killed() {
            return BatchOutcome {
                completed,
                total: actions.len(),
                stopped: Some("killed by user (double-Esc)".into()),
                log,
            };
        }
        if takeover.is_paused() {
            let why = takeover.reason().unwrap_or_else(|| "user took over".into());
            return BatchOutcome {
                completed,
                total: actions.len(),
                stopped: Some(format!("paused: {why}")),
                log,
            };
        }
        if is_session_locked() {
            return BatchOutcome {
                completed,
                total: actions.len(),
                stopped: Some("refused: session is locked or screen saver is active".into()),
                log,
            };
        }
        if is_fullscreen_game() {
            return BatchOutcome {
                completed,
                total: actions.len(),
                stopped: Some("refused: fullscreen game in front".into()),
                log,
            };
        }

        let res: Result<String, String> = match act {
            Action::Click {
                x,
                y,
                button,
                count,
                normalized,
            } => {
                let (px, py) = resolve_point(*x, *y, *normalized, monitor);
                priv_guard.check_point(px, py).and_then(|()| {
                    if !dry_run && button != "right"
                        && let Some(lbl) = ground::label_at_point(px, py)
                    {
                        let fg_title = ground::window_text(unsafe { GetForegroundWindow() });
                        gate::confirm_high_stakes(&lbl, &fg_title, takeover)?;
                    }
                    hooks.before_point(px, py, if *count > 1 { "Double-click" } else { "Click" });
                    if dry_run {
                        Ok(format!("dry-run click ({px},{py}) {button} x{count}"))
                    } else {
                        do_click(px, py, button, *count, speed, takeover)?;
                        Ok(format!("clicked ({px},{py}) {button} x{count}"))
                    }
                })
            }
            Action::ClickText {
                window,
                text,
                count,
            } => {
                // Fast path (OpenDive): try direct UIA InvokePattern (~10 ms, zero cursor move) first!
                if !dry_run && *count <= 1 {
                    match ground::try_invoke_text(window.as_deref(), text, extra_private, |matched, fg_title| {
                        gate::confirm_high_stakes(matched, fg_title, takeover)
                    }) {
                        Ok(Some((px, py, matched))) => {
                            hooks.before_point(px, py, &matched);
                            Ok(format!("invoked {matched:?} via uia-invoke at ({px},{py})"))
                        }
                        Err(e) => Err(e),
                        Ok(None) => ground::find_text_center(window.as_deref(), text, monitor, extra_private)
                            .and_then(|(px, py, matched, via)| {
                                priv_guard.check_point(px, py)?;
                                let fg_title = ground::window_text(unsafe { GetForegroundWindow() });
                                gate::confirm_high_stakes(&matched, &fg_title, takeover)?;
                                hooks.before_point(px, py, &matched);
                                do_click(px, py, "left", *count, speed, takeover)?;
                                Ok(format!("clicked {matched:?} via {via} at ({px},{py})"))
                            }),
                    }
                } else {
                    ground::find_text_center(window.as_deref(), text, monitor, extra_private).and_then(
                        |(px, py, matched, via)| {
                            priv_guard.check_point(px, py)?;
                            if !dry_run {
                                let fg_title = ground::window_text(unsafe { GetForegroundWindow() });
                                gate::confirm_high_stakes(&matched, &fg_title, takeover)?;
                            }
                            hooks.before_point(px, py, &matched);
                            if dry_run {
                                Ok(format!("dry-run click_text ({via}) {matched:?} at ({px},{py})"))
                            } else {
                                do_click(px, py, "left", *count, speed, takeover)?;
                                Ok(format!("clicked {matched:?} via {via} at ({px},{py})"))
                            }
                        },
                    )
                }
            }
            Action::Move { x, y, normalized } => {
                let (px, py) = resolve_point(*x, *y, *normalized, monitor);
                priv_guard.check_point(px, py).and_then(|()| {
                    hooks.before_point(px, py, "Move");
                    if dry_run {
                        Ok(format!("dry-run move ({px},{py})"))
                    } else {
                        glide_to(px, py, speed, takeover)?;
                        Ok(format!("moved to ({px},{py})"))
                    }
                })
            }
            Action::Drag {
                from_x,
                from_y,
                to_x,
                to_y,
                button,
                normalized,
            } => {
                let a = match (*from_x, *from_y) {
                    (Some(fx), Some(fy)) => resolve_point(fx, fy, *normalized, monitor),
                    _ => cursor_pos(),
                };
                let b = resolve_point(*to_x, *to_y, *normalized, monitor);
                priv_guard
                    .check_point(a.0, a.1)
                    .and_then(|()| priv_guard.check_point(b.0, b.1))
                    .and_then(|()| {
                        hooks.before_drag(a, b);
                        if dry_run {
                            Ok(format!("dry-run drag {:?} -> {:?}", a, b))
                        } else {
                            let (down, up) = mouse_buttons(button)?;
                            glide_to(a.0, a.1, speed, takeover)?;
                            send_inputs(&[mouse_in(down, 0)])?;
                            for s in 1..=10 {
                                let cx = a.0 + (b.0 - a.0) * s / 10;
                                let cy = a.1 + (b.1 - a.1) * s / 10;
                                unsafe { SetCursorPos(cx, cy) }.map_err(|e| e.message())?;
                                std::thread::sleep(Duration::from_millis(10));
                            }
                            send_inputs(&[mouse_in(up, 0)])?;
                            Ok(format!("dragged {:?} -> {:?}", a, b))
                        }
                    })
            }
            Action::Scroll {
                x,
                y,
                dy,
                dx,
                normalized,
            } => {
                let (px, py) = resolve_point(*x, *y, *normalized, monitor);
                priv_guard.check_point(px, py).and_then(|()| {
                    hooks.before_point(px, py, "Scroll");
                    if dry_run {
                        Ok(format!("dry-run scroll ({px},{py}) dy={dy} dx={dx}"))
                    } else {
                        glide_to(px, py, speed, takeover)?;
                        if *dy != 0 {
                            send_inputs(&[mouse_in(MOUSEEVENTF_WHEEL, (*dy).clamp(-50, 50) * 120)])?;
                        }
                        if *dx != 0 {
                            send_inputs(&[mouse_in(MOUSEEVENTF_HWHEEL, (*dx).clamp(-50, 50) * 120)])?;
                        }
                        Ok(format!("scrolled ({px},{py}) dy={dy} dx={dx}"))
                    }
                })
            }
            Action::Type { text } => priv_guard.check_foreground().and_then(|()| {
                hooks.status("Typing");
                if dry_run {
                    Ok(format!("dry-run type {} chars", text.chars().count()))
                } else {
                    do_type(text)?;
                    Ok(format!("typed {} chars", text.chars().count()))
                }
            }),
            Action::Keys { combo } => priv_guard.check_foreground().and_then(|()| {
                hooks.status(&format!("Keys {combo}"));
                if dry_run {
                    Ok(format!("dry-run keys {combo}"))
                } else {
                    do_keys(combo)?;
                    Ok(format!("pressed {combo}"))
                }
            }),
            Action::Wait { ms } => {
                let mut left = Duration::from_millis(*ms);
                while !left.is_zero() {
                    if takeover.is_killed() || takeover.is_paused() {
                        break;
                    }
                    let d = left.min(Duration::from_millis(20));
                    std::thread::sleep(d);
                    left = left.saturating_sub(d);
                }
                Ok(format!("waited {ms} ms"))
            }
            Action::WaitFor { text, timeout_ms } => {
                hooks.status(&format!("Waiting for {text}"));
                if dry_run {
                    Ok(format!("dry-run wait_for {text:?} ({timeout_ms} ms)"))
                } else {
                    ground::wait_for_text(
                        text,
                        monitor,
                        Duration::from_millis(*timeout_ms),
                        takeover,
                        extra_private,
                    )
                }
            }
            Action::Focus { window } => {
                let Some(w) = ground::resolve_window(window, extra_private) else {
                    return BatchOutcome {
                        completed,
                        total: actions.len(),
                        stopped: Some(format!("window {window:?} not found")),
                        log,
                    };
                };
                hooks.status(&format!("Focus {}", w.title));
                if dry_run {
                    Ok(format!("dry-run focus {}", w.title))
                } else {
                    unsafe {
                        if IsIconic(w.h()).as_bool() {
                            let _ = ShowWindow(w.h(), SW_RESTORE);
                        }
                        let _ = SetForegroundWindow(w.h());
                    }
                    Ok(format!("focused {}", w.title))
                }
            }
            Action::OpenApp { target } => {
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                let t = crate::reflex::resolve_app_alias(target.trim());
                let lower = t.to_ascii_lowercase();
                if crate::privacy::is_private_process_name(&lower, extra_private) {
                    Err(format!("refused: {t} is a private app"))
                } else if dry_run {
                    Ok(format!("dry-run open {t}"))
                } else {
                    hooks.status(&format!("Opening {t}"));
                    let spawned = if t.starts_with("http://")
                        || t.starts_with("https://")
                        || t.contains(':')
                    {
                        std::process::Command::new("cmd")
                            .args(["/c", "start", "", &t])
                            .creation_flags(CREATE_NO_WINDOW)
                            .spawn()
                    } else {
                        std::process::Command::new(&t).spawn().or_else(|_| {
                            std::process::Command::new("cmd")
                                .args(["/c", "start", "", &t])
                                .creation_flags(CREATE_NO_WINDOW)
                                .spawn()
                        })
                    };
                    match spawned {
                        Ok(c) => Ok(format!("opened {t} (pid {})", c.id())),
                        Err(e) => Err(format!("open {t}: {e}")),
                    }
                }
            }
        };

        match res {
            Ok(msg) => {
                completed += 1;
                log.push(msg);
            }
            Err(e) => {
                log.push(format!("step #{idx}: {e}"));
                return BatchOutcome {
                    completed,
                    total: actions.len(),
                    stopped: Some(e),
                    log,
                };
            }
        }

        if idx + 1 < actions.len() && !matches!(act, Action::Wait { .. }) {
            std::thread::sleep(speed.step_gap());
        }
    }

    BatchOutcome {
        completed,
        total: actions.len(),
        stopped: None,
        log,
    }
}

struct DisarmGuard(TakeoverHandle);
impl Drop for DisarmGuard {
    fn drop(&mut self) {
        self.0.set_armed(false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_full_micro_action_batch() {
        let v = json!([
            {"kind": "click_text", "text": "File"},
            {"kind": "click", "x": 500, "y": 500},
            {"kind": "type", "text": "hello"},
            {"kind": "keys", "combo": "ctrl+s"},
            {"kind": "wait", "ms": 100}
        ]);
        let acts = parse_actions(&v).unwrap();
        assert_eq!(acts.len(), 5);
        assert!(matches!(acts[0], Action::ClickText { .. }));
    }
}

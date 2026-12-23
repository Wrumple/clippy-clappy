//! Ultra-fast batched micro-action executor with per-step Raw Input takeover checks, privacy
//! firewall, spend/destructive confirmation gate, and pixel-exact `click_text`.

use crate::capture::{Rect, ensure_desktop_ready, is_fullscreen_game};
use crate::config::Speed;
use crate::gate;
use crate::ground;
use crate::privacy::PrivacyGuard;
use crate::takeover::TakeoverHandle;
use serde_json::Value;
use std::time::Duration;
use windows::Win32::Foundation::POINT;
use windows::Win32::UI::Input::KeyboardAndMouse::*;
use windows::Win32::UI::WindowsAndMessaging::{
    GetCursorPos, GetForegroundWindow, GetSystemMetrics, SM_SWAPBUTTON, SetCursorPos,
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
    /// Scroll the window in front ("scroll down"): where the pointer is when it is over that
    /// window already, else in the window's middle. Only the reflex planner builds this.
    ScrollFront {
        dy: i32,
        dx: i32,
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
    /// Start an installed app the user named themselves. Only the reflex planner builds this
    /// (from the user's own words): a model cannot ask for it, its `open_app` stays gated.
    LaunchApp {
        name: String,
        id: String,
    },
    /// Wait until the window of the launch just before this is in front and ready for keys.
    WaitOpened {
        timeout_ms: u64,
    },
    /// Close the windows of an app the user named ("close notepad"), as its X button would:
    /// the app still asks to save. `all` = every such window, else the front one. Only the
    /// reflex planner builds this.
    CloseWindow {
        app: String,
        all: bool,
    },
    /// Lock Windows. Only the reflex planner builds this, and the one below.
    Lock,
    /// Windows' and the apps' dark (`true`) or light mode.
    DarkMode(bool),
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
            let n = item
                .get(k)
                .and_then(Value::as_i64)
                .ok_or_else(|| format!("action #{idx} ({kind}) missing integer {k}"))?;
            i32::try_from(n).map_err(|_| format!("action #{idx} ({kind}) {k}={n} out of i32 range"))
        };
        let opt_i = |k: &str| -> Result<Option<i32>, String> {
            match item.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => {
                    let n = v
                        .as_i64()
                        .ok_or_else(|| format!("action #{idx} ({kind}) invalid integer {k}"))?;
                    i32::try_from(n)
                        .map(Some)
                        .map_err(|_| format!("action #{idx} ({kind}) {k}={n} out of i32 range"))
                }
            }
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
                    item.get("count")
                        .and_then(Value::as_u64)
                        .unwrap_or(1)
                        .clamp(1, 3) as u32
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
                let count = item
                    .get("count")
                    .and_then(Value::as_u64)
                    .unwrap_or(1)
                    .clamp(1, 3) as u32;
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
                from_x: opt_i("from_x")?,
                from_y: opt_i("from_y")?,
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
                x: opt_i("x")?.unwrap_or(500),
                y: opt_i("y")?.unwrap_or(500),
                dy: item
                    .get("dy")
                    .and_then(Value::as_i64)
                    .unwrap_or(0)
                    .clamp(-50, 50) as i32,
                dx: item
                    .get("dx")
                    .and_then(Value::as_i64)
                    .unwrap_or(0)
                    .clamp(-50, 50) as i32,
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

/// How long an injected key or mouse button stays down. Zero (press and release in the same
/// `SendInput` batch) is ignored by many modern apps; 2 ms is already enough for them.
const KEY_HOLD: Duration = Duration::from_millis(12);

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
        "volumemute" | "mute" => 0xAD,
        "volumedown" => 0xAE,
        "volumeup" => 0xAF,
        "medianext" => 0xB0,
        "mediaprev" => 0xB1,
        "mediastop" => 0xB2,
        "mediaplay" | "playpause" => 0xB3,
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
            if (c as u32) > 0xFFFF {
                return None;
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
        "middle" => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
        other => return Err(format!("unknown mouse button {other:?}")),
    })
}

fn cursor_pos() -> (i32, i32) {
    let mut pt = POINT::default();
    let _ = unsafe { GetCursorPos(&mut pt) };
    (pt.x, pt.y)
}

/// Where "scroll down" scrolls: the pointer's own place when it is over the window in front
/// (nothing moves), else the middle of that window. `true` = the pointer has to move there.
fn front_scroll_point() -> (i32, i32, bool) {
    use windows::Win32::Foundation::RECT;
    use windows::Win32::UI::WindowsAndMessaging::{GA_ROOT, GetAncestor, GetWindowRect, WindowFromPoint};
    let (cx, cy) = cursor_pos();
    let fg = unsafe { GetForegroundWindow() };
    if fg.0.is_null() {
        return (cx, cy, false);
    }
    let under = unsafe { WindowFromPoint(POINT { x: cx, y: cy }) };
    if !under.0.is_null() && unsafe { GetAncestor(under, GA_ROOT) } == unsafe { GetAncestor(fg, GA_ROOT) } {
        return (cx, cy, false);
    }
    let mut r = RECT::default();
    if unsafe { GetWindowRect(fg, &mut r) }.is_err() || r.right <= r.left || r.bottom <= r.top {
        return (cx, cy, false);
    }
    ((r.left + r.right) / 2, (r.top + r.bottom) / 2, true)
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
        let cx = (i64::from(sx) + (i64::from(x) - i64::from(sx)) * i64::from(i) / i64::from(steps))
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let cy = (i64::from(sy) + (i64::from(y) - i64::from(sy)) * i64::from(i) / i64::from(steps))
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        unsafe { SetCursorPos(cx, cy) }.map_err(|e| e.message())?;
        std::thread::sleep(Duration::from_millis(7));
    }
    Ok(())
}

fn do_click(x: i32, y: i32, button: &str, count: u32, speed: Speed, takeover: &TakeoverHandle) -> Result<(), String> {
    let (down, up) = mouse_buttons(button)?;
    glide_to(x, y, speed, takeover)?;
    std::thread::sleep(Duration::from_millis(8));
    let n = count.clamp(1, 3);
    for i in 0..n {
        if takeover.is_killed() || takeover.is_paused() {
            return Err("paused by user takeover".into());
        }
        send_inputs(&[mouse_in(down, 0)])?;
        {
            // Released on every path out of the hold, like a drag.
            let _release = MouseUpGuard(up);
            std::thread::sleep(KEY_HOLD);
        }
        if i + 1 < n {
            std::thread::sleep(Duration::from_millis(35));
        }
    }
    Ok(())
}

/// Asks before an Enter that pays or deletes for good, in a field as on a button.
fn ask_before_enter(takeover: &TakeoverHandle, priv_guard: &mut PrivacyGuard) -> Result<(), String> {
    let Some(label) = ground::enter_would_press() else { return Ok(()) };
    let title = ground::window_text(unsafe { GetForegroundWindow() });
    gate::confirm_high_stakes(&label, &title, takeover)?;
    priv_guard.check_foreground()?;
    if ground::enter_would_press().as_deref() == Some(label.as_str()) {
        Ok(())
    } else {
        Err("aborted: target changed while confirmation dialog was open".into())
    }
}

/// Type text into whatever has the keyboard. Enter and Tab are real key presses; the text
/// between them goes in whole where the focused control can take it (see [`type_run`]).
fn do_type(
    text: &str,
    takeover: &TakeoverHandle,
    priv_guard: &mut PrivacyGuard,
) -> Result<(), String> {
    let mut run = String::new();
    for ch in text.chars() {
        match ch {
            '\r' => {}
            '\n' | '\t' => {
                type_run(&run, takeover, priv_guard)?;
                run.clear();
                if takeover.is_killed() || takeover.is_paused() {
                    return Err("paused by user takeover".into());
                }
                priv_guard.check_foreground()?;
                // The Tab before it may have led to another control than the one it began in.
                if ch == '\n' {
                    ask_before_enter(takeover, priv_guard)?;
                }
                // Enter and Tab act on the app (submit, next field): they need a real hold,
                // an instant press is dropped by modern apps the same way Alt+F4 is.
                let vk = if ch == '\n' { VK_RETURN } else { VK_TAB };
                let pressed = send_inputs(&[key_in(vk, false)]);
                std::thread::sleep(KEY_HOLD);
                let released = send_inputs(&[key_in(vk, true)]);
                pressed.and(released)?;
            }
            c => run.push(c),
        }
    }
    type_run(&run, takeover, priv_guard)
}

/// One stretch of text without Enter or Tab.
///
/// Injected keystrokes are not safe in every app: Notepad spell-checks each finished word and
/// throws away the keys that arrive meanwhile ("Hello from Clippy 123" came out as
/// "Hello ippy 123" about one time in five, at any typing speed). A classic edit control
/// takes the whole text in one message instead, which cannot lose a letter. Everything else
/// (browsers, terminals, modern text boxes) still gets keystrokes.
fn type_run(
    text: &str,
    takeover: &TakeoverHandle,
    priv_guard: &mut PrivacyGuard,
) -> Result<(), String> {
    if text.is_empty() {
        return Ok(());
    }
    if takeover.is_killed() || takeover.is_paused() {
        return Err("paused by user takeover".into());
    }
    priv_guard.check_foreground()?;
    if let Some(edit) = ground::focused_edit_control()
        && ground::insert_text_in_edit(edit, text)
    {
        std::thread::sleep(Duration::from_millis(4));
        return Ok(());
    }
    key_in_text(text, takeover, priv_guard)
}

/// Send text as keystrokes in character-aligned chunks (never splitting a SHIFT+key sequence),
/// checking takeover and foreground privacy before every chunk.
fn key_in_text(
    text: &str,
    takeover: &TakeoverHandle,
    priv_guard: &mut PrivacyGuard,
) -> Result<(), String> {
    let mut chunk: Vec<INPUT> = Vec::with_capacity(200);
    let flush = |buf: &mut Vec<INPUT>, pg: &mut PrivacyGuard| -> Result<(), String> {
        if buf.is_empty() {
            return Ok(());
        }
        if takeover.is_killed() || takeover.is_paused() {
            buf.clear();
            return Err("paused by user takeover".into());
        }
        pg.check_foreground()?;
        let r = send_inputs(buf);
        buf.clear();
        if r.is_err() {
            // Release VK_SHIFT defensively in case SendInput stopped mid-chunk.
            let _ = unsafe { SendInput(&[key_in(VK_SHIFT, true)], size_of::<INPUT>() as i32) };
        }
        r?;
        std::thread::sleep(Duration::from_millis(4));
        Ok(())
    };

    for ch in text.chars() {
        let mut evs: Vec<INPUT> = Vec::with_capacity(4);
        match ch {
            c if c.is_ascii() && (c as u32) >= 0x20 && (c as u32) <= 0x7E => {
                let scanned = unsafe { VkKeyScanW(c as u16) };
                let shift_state = (scanned >> 8) & 0xFF;
                let vk = (scanned as u16) & 0xFF;
                if scanned != -1 && (shift_state == 0 || shift_state == 1) && vk != 0 {
                    let need_shift = shift_state == 1;
                    if need_shift {
                        evs.push(key_in(VK_SHIFT, false));
                    }
                    evs.push(key_in(VIRTUAL_KEY(vk), false));
                    evs.push(key_in(VIRTUAL_KEY(vk), true));
                    if need_shift {
                        evs.push(key_in(VK_SHIFT, true));
                    }
                } else {
                    evs.push(unicode_in(c as u16, false));
                    evs.push(unicode_in(c as u16, true));
                }
            }
            _ => {
                let mut buf = [0u16; 2];
                for &mut u in ch.encode_utf16(&mut buf) {
                    evs.push(unicode_in(u, false));
                    evs.push(unicode_in(u, true));
                }
            }
        }
        if chunk.len() + evs.len() > 200 {
            flush(&mut chunk, priv_guard)?;
        }
        chunk.extend(evs);
    }
    flush(&mut chunk, priv_guard)
}

struct MouseUpGuard(MOUSE_EVENT_FLAGS);
impl Drop for MouseUpGuard {
    fn drop(&mut self) {
        let _ = unsafe { SendInput(&[mouse_in(self.0, 0)], size_of::<INPUT>() as i32) };
    }
}

/// What was on screen just before a launch, so the window it produces can be told apart.
struct OpenWatch {
    before: std::collections::HashMap<isize, String>,
    /// Title / process text of the app, to find its window when it was already running.
    hint: Option<String>,
    web: bool,
    extra_private: Vec<String>,
}

static PENDING_RAISES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Counts windows brought to the front after a launch (`Action::WaitOpened` waits on it).
static RAISE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Launches of the last 3 s whose window has not shown yet.
static OPENING_NOW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// When a window was last brought to the front, in ms on [`clock_ms`] (0 = never).
static LAST_RAISE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Bumped each time text or keys are about to be sent (see [`settle_after_open`]).
static INPUT_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn clock_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

/// Keys sent to a window that is still opening are lost (its first characters went missing
/// when "type ..." came right after "open notepad"). Before typing or pressing keys: let a
/// launch that is under way show its window, and give a just-shown window a moment to take
/// the keyboard.
fn settle_after_open(takeover: &TakeoverHandle) {
    use std::sync::atomic::Ordering;
    const FOCUS_SETTLE_MS: u64 = 400;
    let end = std::time::Instant::now() + Duration::from_secs(3);
    while OPENING_NOW.load(Ordering::Acquire) > 0
        && std::time::Instant::now() < end
        && !takeover.is_killed()
        && !takeover.is_paused()
    {
        std::thread::sleep(Duration::from_millis(30));
    }
    let last = LAST_RAISE_MS.load(Ordering::Acquire);
    if last != 0 {
        let since = clock_ms().saturating_sub(last);
        if since < FOCUS_SETTLE_MS {
            std::thread::sleep(Duration::from_millis(FOCUS_SETTLE_MS - since));
        }
    }
    // From here the keyboard belongs to the window in front: a raise watcher that has shown
    // its window stops, so it cannot move the focus in the middle of the text.
    INPUT_EPOCH.fetch_add(1, Ordering::AcqRel);
}

const BROWSER_PROCESSES: &[&str] = &[
    "msedge.exe", "chrome.exe", "firefox.exe", "brave.exe", "opera.exe", "vivaldi.exe", "arc.exe",
    "zen.exe", "librewolf.exe",
];

impl OpenWatch {
    fn start(hint: Option<String>, web: bool, extra_private: &[String]) -> Self {
        let before = ground::list_all_windows(extra_private)
            .into_iter()
            .map(|w| (w.hwnd, w.title))
            .collect();
        Self {
            before,
            hint: hint.map(|h| h.to_ascii_lowercase()).filter(|h| h.len() >= 3),
            web,
            extra_private: extra_private.to_vec(),
        }
    }

    /// Bring what the launch opens to the front, off-thread: the reply stays instant and a
    /// slow cold start is still raised when its window finally shows.
    ///
    /// A launch asked for by voice, by another program or by the model comes from a process that
    /// does not own the foreground, so Windows opens the new window *behind* the current one
    /// and only flashes its taskbar button: to the user that reads as "it did not open".
    fn raise_when_opened(self) {
        use std::sync::atomic::Ordering;
        PENDING_RAISES.fetch_add(1, Ordering::AcqRel);
        OPENING_NOW.fetch_add(1, Ordering::AcqRel);
        /// Keeps both counters right on every way out of the thread (or a failed spawn).
        struct Done {
            opening: bool,
        }
        impl Done {
            fn shown(&mut self) {
                if std::mem::take(&mut self.opening) {
                    OPENING_NOW.fetch_sub(1, Ordering::AcqRel);
                }
            }
        }
        impl Drop for Done {
            fn drop(&mut self) {
                self.shown();
                PENDING_RAISES.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let done = Done { opening: true };
        let spawned = std::thread::Builder::new().name("clappy-raise".into()).spawn(move || {
            let mut done = done;
            let own_pid = std::process::id();
            let started = std::time::Instant::now();
            let mut raised: Vec<isize> = Vec::new();
            let mut raised_pid: Option<u32> = None;
            let mut first_raise: Option<std::time::Instant> = None;
            let mut tried_existing = false;
            let epoch = INPUT_EPOCH.load(Ordering::Acquire);
            loop {
                let age = started.elapsed();
                // Typing has started in the window this launch showed: raising a late popup
                // or second window of the app now would swallow letters ("Hello ippy 123").
                if first_raise.is_some() && INPUT_EPOCH.load(Ordering::Acquire) != epoch {
                    break;
                }
                if age > Duration::from_secs(3) {
                    // Slow starter: stop holding back the user's next keys for it.
                    done.shown();
                }
                // A splash screen is followed by the real window: keep watching a little.
                if age > Duration::from_secs(12)
                    || first_raise.is_some_and(|t| t.elapsed() > Duration::from_millis(1_200))
                {
                    break;
                }
                let wins = ground::list_windows(&self.extra_private);
                let hinted = |w: &ground::WinInfo| {
                    self.hint.as_deref().is_some_and(|h| {
                        w.title.to_ascii_lowercase().contains(h)
                            || w.process.to_ascii_lowercase().contains(h)
                    })
                };
                let is_browser = |w: &ground::WinInfo| {
                    BROWSER_PROCESSES.contains(&w.process.to_ascii_lowercase().as_str())
                };
                let fresh: Vec<&ground::WinInfo> = wins
                    .iter()
                    .filter(|w| w.pid != own_pid && !raised.contains(&w.hwnd))
                    .filter(|w| match self.before.get(&w.hwnd) {
                        None => !self.web || is_browser(w),
                        // A browser that was already open shows the page in a new tab: same
                        // window, new title.
                        Some(old) => self.web && is_browser(w) && *old != w.title,
                    })
                    .filter(|w| raised_pid.is_none_or(|p| p == w.pid))
                    .collect();
                let pick = fresh.iter().find(|w| hinted(w)).or(fresh.first()).copied();
                if let Some(w) = pick {
                    ground::bring_to_front(w.h());
                    raised.push(w.hwnd);
                    raised_pid = Some(w.pid);
                    first_raise.get_or_insert_with(std::time::Instant::now);
                    LAST_RAISE_MS.store(clock_ms(), Ordering::Release);
                    RAISE_COUNT.fetch_add(1, Ordering::AcqRel);
                    done.shown();
                } else if !tried_existing
                    && first_raise.is_none()
                    && age > Duration::from_millis(1_200)
                    && self.hint.is_some()
                {
                    // Nothing new: the app was already running (maybe minimized). Show it.
                    tried_existing = true;
                    if let Some(w) = ground::list_all_windows(&self.extra_private)
                        .iter()
                        .find(|w| w.pid != own_pid && hinted(w))
                    {
                        ground::bring_to_front(w.h());
                        first_raise.get_or_insert_with(std::time::Instant::now);
                        LAST_RAISE_MS.store(clock_ms(), Ordering::Release);
                        RAISE_COUNT.fetch_add(1, Ordering::AcqRel);
                        done.shown();
                    }
                }
                std::thread::sleep(Duration::from_millis(90));
            }
        });
        // `done` moved into the closure: a failed spawn drops it there, keeping the count right.
        let _ = spawned;
    }
}

/// Let launches that are still coming to the front finish (a `--once` run would otherwise
/// exit first and leave the new window behind the others).
pub fn finish_pending_raises(max: Duration) {
    let end = std::time::Instant::now() + max;
    while PENDING_RAISES.load(std::sync::atomic::Ordering::Acquire) > 0
        && std::time::Instant::now() < end
    {
        std::thread::sleep(Duration::from_millis(40));
    }
}

/// Window text to look for after opening one of the built-in targets.
fn window_hint_for_target(target: &str) -> Option<String> {
    let t = target.to_ascii_lowercase();
    let hint = match t.as_str() {
        "wt.exe" => "terminal",
        "calc.exe" => "calculator",
        "mspaint.exe" => "paint",
        "taskmgr.exe" => "task manager",
        "ms-clock:" => "clock",
        "ms-photos:" => "photos",
        "ms-windows-store:" => "store",
        "explorer.exe" | "ms-screenclip:" => return None,
        _ if t.starts_with("ms-settings:") => "settings",
        _ if t.starts_with("shell:") => return None,
        _ => return t.strip_suffix(".exe").map(str::to_string),
    };
    Some(hint.to_string())
}

/// Apps a model may start without a confirmation: (what it may call them, Start menu name).
const TRUSTED_APP_NAMES: &[(&str, &str)] = &[
    ("chrome", "Google Chrome"),
    ("google chrome", "Google Chrome"),
    ("msedge", "Microsoft Edge"),
    ("edge", "Microsoft Edge"),
    ("microsoft edge", "Microsoft Edge"),
    ("firefox", "Firefox"),
    ("brave", "Brave"),
    ("code", "Visual Studio Code"),
    ("vscode", "Visual Studio Code"),
    ("vs code", "Visual Studio Code"),
    ("visual studio code", "Visual Studio Code"),
    ("spotify", "Spotify"),
    ("spotify:", "Spotify"),
    ("discord", "Discord"),
    ("discord:", "Discord"),
    ("steam", "Steam"),
    ("steam:", "Steam"),
    ("obsidian", "Obsidian"),
    ("obsidian:", "Obsidian"),
];

fn refuse_if_private(app: &crate::apps::InstalledApp, extra_private: &[String]) -> Result<(), String> {
    if crate::privacy::is_private_process_name(&app.id, extra_private)
        || crate::privacy::is_private_process_name(&app.name, extra_private)
    {
        return Err(format!("refused: {} is a private app", app.name));
    }
    Ok(())
}

fn launch_and_raise(app: &crate::apps::InstalledApp, extra_private: &[String]) -> Result<(), String> {
    let watch = OpenWatch::start(Some(crate::apps::window_hint(&app.name)), false, extra_private);
    crate::apps::launch(app)?;
    watch.raise_when_opened();
    Ok(())
}

/// Run a model's (or the planner's) `open_app` target and report what really happened.
fn open_target(
    target: &str,
    extra_private: &[String],
    dry_run: bool,
    takeover: &TakeoverHandle,
    hooks: &mut dyn ActionHooks,
) -> Result<String, String> {
    use crate::apps::{self, Lookup};
    let t = crate::reflex::resolve_app_alias(target.trim());
    if crate::privacy::is_private_process_name(&t, extra_private) {
        return Err(format!("refused: {t} is a private app"));
    }
    if dry_run {
        return Ok(format!("dry-run open {t}"));
    }
    if crate::reflex::is_safe_http_url(&t) {
        hooks.status(&format!("Opening {t}"));
        let watch = OpenWatch::start(None, true, extra_private);
        apps::shell_open(&t).map_err(|e| format!("could not open {t}: {e}"))?;
        watch.raise_when_opened();
        return Ok(format!("opened {t}"));
    }
    let low = t.to_ascii_lowercase();
    let trusted = TRUSTED_APP_NAMES.iter().find(|(said, _)| *said == low).map(|(_, name)| *name);
    if trusted.is_none() && crate::reflex::is_allowlisted_app_target(&t) {
        hooks.status(&format!("Opening {t}"));
        let watch = OpenWatch::start(window_hint_for_target(&t), false, extra_private);
        if !t.contains(':')
            && let Ok(child) = std::process::Command::new(&t).spawn()
        {
            watch.raise_when_opened();
            return Ok(format!("opened {t} (pid {})", child.id()));
        }
        apps::shell_open(&t).map_err(|e| format!("could not open {t}: {e}"))?;
        watch.raise_when_opened();
        return Ok(format!("opened {t}"));
    }
    // A name, not a path ("Spotify", "KiCad"): the Start menu knows how to start it.
    let is_path = t.contains(['\\', '/'])
        || (t.contains(':') && trusted.is_none())
        || [".exe", ".bat", ".cmd", ".com", ".lnk", ".msc", ".ps1"].iter().any(|e| low.ends_with(e));
    if !is_path {
        return match apps::find_or_recheck(trusted.unwrap_or(&t), if trusted.is_some() { 76 } else { apps::WEAK_MATCH }) {
            Lookup::Found(app) => {
                refuse_if_private(&app, extra_private)?;
                if trusted.is_none() {
                    // Not on the allowlist: the owner decides, as for any other launch.
                    gate::confirm_untrusted_launch(&app.name, takeover)?;
                }
                hooks.status(&format!("Opening {}", app.name));
                launch_and_raise(&app, extra_private)?;
                Ok(format!("opened {}", app.name))
            }
            Lookup::Ambiguous(names) => {
                Err(format!("\"{t}\" matches several apps: {}", names.join(", ")))
            }
            Lookup::None => Err(format!("{} is not installed", trusted.unwrap_or(&t))),
        };
    }
    // Never execute arbitrary commands/URLs via cmd.exe; require explicit user confirmation.
    gate::confirm_untrusted_launch(&t, takeover)?;
    hooks.status(&format!("Opening {t}"));
    std::process::Command::new(&t)
        .spawn()
        .map(|c| format!("opened {t} (pid {})", c.id()))
        .map_err(|e| format!("open {t}: {e}"))
}

/// Returns true if `combo` is a valid non-empty key combo (`enter`, `ctrl+l`, `alt+f4`, etc.).
pub fn is_valid_key_combo(combo: &str) -> bool {
    let c = combo.trim();
    if c.is_empty() {
        return false;
    }
    if c == "+" {
        return true;
    }
    let parts: Vec<&str> = c.split('+').filter(|p| !p.is_empty()).collect();
    !parts.is_empty() && parts.iter().all(|p| vk_of(p).is_some())
}

/// A key combo as people say it: "the enter key", "page down", "control shift t", "down arrow",
/// "ctrl + c". `None` when the words are not keys.
pub fn spoken_combo(said: &str) -> Option<String> {
    let mut s = said.trim().trim_end_matches(['.', '!', '?']).trim().to_ascii_lowercase();
    if s == "+" {
        return Some(s);
    }
    if let Some(rest) = s.strip_prefix("the ") {
        s = rest.trim_start().to_string();
    }
    // Not " button": "press the x button" is the window's close button, not the letter.
    for tail in [" keys", " key"] {
        if let Some(rest) = s.strip_suffix(tail) {
            s = rest.trim_end().to_string();
        }
    }
    for (two, one) in [
        ("page down", "pagedown"),
        ("page up", "pageup"),
        ("down arrow", "down"),
        ("up arrow", "up"),
        ("left arrow", "left"),
        ("right arrow", "right"),
        ("arrow down", "down"),
        ("arrow up", "up"),
        ("arrow left", "left"),
        ("arrow right", "right"),
        ("back space", "backspace"),
        ("space bar", "space"),
        ("spacebar", "space"),
        ("windows key", "win"),
    ] {
        s = s.replace(two, one);
    }
    let words: Vec<&str> = s.split(|c: char| c.is_whitespace() || c == '+').filter(|p| !p.is_empty()).collect();
    // "control and c" is one chord; "tab and enter" is two keys one after the other, not ours.
    let is_modifier = |w: &str| matches!(w, "ctrl" | "control" | "shift" | "alt" | "win" | "windows" | "cmd");
    if let Some(i) = words.iter().position(|w| *w == "and")
        && !words[..i].iter().all(|w| is_modifier(w))
    {
        return None;
    }
    let combo = words.into_iter().filter(|w| *w != "and").collect::<Vec<_>>().join("+");
    is_valid_key_combo(&combo).then_some(combo)
}

/// Keys that Windows itself takes, whatever window is in front: a private one gets nothing.
fn reaches_no_window(combo: &str) -> bool {
    matches!(
        combo.trim().to_ascii_lowercase().as_str(),
        "volumeup" | "volumedown" | "volumemute" | "mediaplay" | "medianext" | "mediaprev" | "mediastop" | "win+d" | "win+m"
    )
}

fn set_dark_mode(on: bool) -> Result<(), String> {
    use windows::Win32::Foundation::{LPARAM, WPARAM};
    use windows::Win32::System::Registry::{HKEY_CURRENT_USER, REG_DWORD, RegSetKeyValueW};
    use windows::Win32::UI::WindowsAndMessaging::{HWND_BROADCAST, SMTO_ABORTIFHUNG, SendMessageTimeoutW, WM_SETTINGCHANGE};
    use windows::core::w;
    let light = u32::from(!on);
    for name in [w!("AppsUseLightTheme"), w!("SystemUsesLightTheme")] {
        let key = w!("Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize");
        unsafe { RegSetKeyValueW(HKEY_CURRENT_USER, key, name, REG_DWORD.0, Some((&raw const light).cast()), 4) }
            .ok()
            .map_err(|e| format!("Windows kept its colors: {}", e.message()))?;
    }
    let what = w!("ImmersiveColorSet");
    unsafe {
        SendMessageTimeoutW(HWND_BROADCAST, WM_SETTINGCHANGE, WPARAM(0), LPARAM(what.as_ptr() as isize), SMTO_ABORTIFHUNG, 200, None);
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
    // Press, hold, release as separate injections. Sent as one instant batch the keys are
    // down for zero time, and WinUI / XAML apps (Notepad, Settings, Terminal) then ignore
    // system combos: "close window" (Alt+F4) reported success and closed nothing.
    let downs: Vec<INPUT> = vks.iter().map(|&v| key_in(VIRTUAL_KEY(v), false)).collect();
    let ups: Vec<INPUT> = vks.iter().rev().map(|&v| key_in(VIRTUAL_KEY(v), true)).collect();
    let pressed = send_inputs(&downs);
    std::thread::sleep(KEY_HOLD);
    // Always release, even after a blocked press: a key left down types on its own.
    let released = send_inputs(&ups);
    pressed.and(released)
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
    let mut raise_mark = RAISE_COUNT.load(std::sync::atomic::Ordering::Acquire);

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
        if let Err(why) = ensure_desktop_ready() {
            return BatchOutcome {
                completed,
                total: actions.len(),
                stopped: Some(format!("refused: {why}")),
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
                        && gate::requires_confirmation(&lbl)
                    {
                        let fg_title = ground::window_text(unsafe { GetForegroundWindow() });
                        gate::confirm_high_stakes(&lbl, &fg_title, takeover)?;
                        // Post-modal TOCTOU re-validation: verify window & control did not change!
                        priv_guard.check_point(px, py)?;
                        if ground::label_at_point(px, py).as_deref() != Some(lbl.as_str()) {
                            return Err("aborted: target changed while confirmation dialog was open".into());
                        }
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
                if !dry_run && *count <= 1 {
                    // A yes holds for the click that follows where the press itself did not work.
                    let yes = std::cell::RefCell::new(None);
                    match ground::try_invoke_text(window.as_deref(), text, extra_private, |matched, fg_title| {
                        gate::confirm_high_stakes(matched, fg_title, takeover)?;
                        *yes.borrow_mut() = Some(matched.to_string());
                        Ok(())
                    }) {
                        Ok(Some((px, py, matched))) => {
                            hooks.before_point(px, py, &matched);
                            Ok(format!("invoked {matched:?} via uia-invoke at ({px},{py})"))
                        }
                        Err(e) => Err(e),
                        Ok(None) => ground::find_text_center(window.as_deref(), text, monitor, extra_private)
                            .and_then(|(px, py, matched, via)| {
                                priv_guard.check_point(px, py)?;
                                if yes.borrow().as_deref() != Some(matched.as_str()) && gate::requires_confirmation(&matched) {
                                    let fg_title = ground::window_text(unsafe { GetForegroundWindow() });
                                    gate::confirm_high_stakes(&matched, &fg_title, takeover)?;
                                    priv_guard.check_point(px, py)?;
                                }
                                hooks.before_point(px, py, &matched);
                                do_click(px, py, "left", *count, speed, takeover)?;
                                Ok(format!("clicked {matched:?} via {via} at ({px},{py})"))
                            }),
                    }
                } else {
                    ground::find_text_center(window.as_deref(), text, monitor, extra_private).and_then(
                        |(px, py, matched, via)| {
                            priv_guard.check_point(px, py)?;
                            if !dry_run && gate::requires_confirmation(&matched) {
                                let fg_title = ground::window_text(unsafe { GetForegroundWindow() });
                                gate::confirm_high_stakes(&matched, &fg_title, takeover)?;
                                priv_guard.check_point(px, py)?;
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
                            // RAII guard guarantees mouse button is always released on takeover or error.
                            let _release = MouseUpGuard(up);
                            for s in 1..=10 {
                                if takeover.is_killed() || takeover.is_paused() {
                                    return Err("paused by user takeover during drag".into());
                                }
                                let cx = (i64::from(a.0) + (i64::from(b.0) - i64::from(a.0)) * s / 10)
                                    .clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                                    as i32;
                                let cy = (i64::from(a.1) + (i64::from(b.1) - i64::from(a.1)) * s / 10)
                                    .clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                                    as i32;
                                unsafe { SetCursorPos(cx, cy) }.map_err(|e| e.message())?;
                                std::thread::sleep(Duration::from_millis(10));
                            }
                            drop(_release);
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
            Action::ScrollFront { dy, dx } => {
                let (px, py, moves) = front_scroll_point();
                priv_guard.check_point(px, py).and_then(|()| {
                    if dry_run {
                        return Ok(format!("dry-run scroll ({px},{py}) dy={dy} dx={dx}"));
                    }
                    if moves {
                        hooks.before_point(px, py, "Scroll");
                        glide_to(px, py, speed, takeover)?;
                    }
                    if *dy != 0 {
                        send_inputs(&[mouse_in(MOUSEEVENTF_WHEEL, (*dy).clamp(-50, 50) * 120)])?;
                    }
                    if *dx != 0 {
                        send_inputs(&[mouse_in(MOUSEEVENTF_HWHEEL, (*dx).clamp(-50, 50) * 120)])?;
                    }
                    Ok(format!("scrolled ({px},{py}) dy={dy} dx={dx}"))
                })
            }
            Action::Type { text } => priv_guard.check_foreground().and_then(|()| {
                hooks.status("Typing");
                if dry_run {
                    Ok(format!("dry-run type {} chars", text.chars().count()))
                } else {
                    settle_after_open(takeover);
                    // The window that just came up may be a private one.
                    priv_guard.check_foreground()?;
                    if let Some(menu) = ground::menu_under_focus() {
                        // Letters sent to an open menu are commands, not text.
                        return Err(format!(
                            "not typed: a {menu} is open and would take the letters as shortcuts. \
                             Press escape or click the text field first"
                        ));
                    }
                    if let Some((kind, name)) = crate::controls::focused()
                        && kind.eats_typing()
                    {
                        // Space and Enter typed onto a button press it. The window's one
                        // editor is where the text was meant to go; with several, ask.
                        let editor = crate::controls::snapshot(extra_private)
                            .and_then(|s| s.main_editor().map(|c| c.center()));
                        let Some((ex, ey)) = editor else {
                            return Err(format!(
                                "not typed: the keyboard is on the {} {name:?}, not in a text \
                                 field. Click the text field first",
                                kind.label()
                            ));
                        };
                        priv_guard.check_point(ex, ey)?;
                        hooks.before_point(ex, ey, "Click");
                        do_click(ex, ey, "left", 1, speed, takeover)?;
                        std::thread::sleep(Duration::from_millis(80));
                        priv_guard.check_foreground()?;
                    }
                    do_type(text, takeover, &mut priv_guard)?;
                    Ok(format!("typed {} chars", text.chars().count()))
                }
            }),
            Action::Lock if dry_run => Ok("dry-run lock".to_string()),
            Action::Lock => unsafe { windows::Win32::System::Shutdown::LockWorkStation() }
                .map(|()| "locked".to_string())
                .map_err(|e| format!("Windows did not lock: {}", e.message())),
            Action::DarkMode(on) if dry_run => Ok(format!("dry-run dark mode {on}")),
            Action::DarkMode(on) => set_dark_mode(*on).map(|()| format!("dark mode {on}")),
            Action::Keys { combo } if reaches_no_window(combo) => {
                hooks.status(&format!("Keys {combo}"));
                if dry_run { Ok(()) } else { do_keys(combo) }.map(|()| format!("pressed {combo}"))
            }
            Action::Keys { combo } => priv_guard.check_foreground().and_then(|()| {
                let lc = combo.trim().to_ascii_lowercase();
                if !dry_run && matches!(lc.rsplit('+').next().map(str::trim), Some("enter" | "return")) {
                    ask_before_enter(takeover, &mut priv_guard)?;
                }
                if !dry_run
                    && lc == "space"
                    && let Some(lbl) = ground::focused_label()
                    && gate::requires_confirmation(&lbl)
                {
                    let fg_title = ground::window_text(unsafe { GetForegroundWindow() });
                    gate::confirm_high_stakes(&lbl, &fg_title, takeover)?;
                    priv_guard.check_foreground()?;
                }
                hooks.status(&format!("Keys {combo}"));
                if dry_run {
                    Ok(format!("dry-run keys {combo}"))
                } else {
                    settle_after_open(takeover);
                    priv_guard.check_foreground()?;
                    do_keys(combo)?;
                    Ok(format!("pressed {combo}"))
                }
            }),
            Action::Wait { ms } => {
                let mut left = Duration::from_millis(*ms);
                let mut interrupted = false;
                while !left.is_zero() {
                    if takeover.is_killed() || takeover.is_paused() {
                        interrupted = true;
                        break;
                    }
                    let d = left.min(Duration::from_millis(20));
                    std::thread::sleep(d);
                    left = left.saturating_sub(d);
                }
                if interrupted {
                    Err("interrupted by user takeover".into())
                } else {
                    Ok(format!("waited {ms} ms"))
                }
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
                let Some(w) = ground::find_window_to_focus(window, extra_private) else {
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
                    if ground::bring_to_front(w.h()) {
                        Ok(format!("focused {}", w.title))
                    } else {
                        Err(format!("Windows kept {} in the background", w.title))
                    }
                }
            }
            Action::CloseWindow { app, all } => {
                let wins: Vec<ground::WinInfo> = ground::list_all_windows(extra_private)
                    .into_iter()
                    .filter(|w| crate::reflex::names_window(app, &w.process, &w.title))
                    .take(if *all { usize::MAX } else { 1 })
                    .collect();
                if wins.is_empty() {
                    Err(format!("no {app} window is open"))
                } else if dry_run {
                    Ok(format!("dry-run close {} window(s) of {app}", wins.len()))
                } else {
                    use windows::Win32::Foundation::{LPARAM, WPARAM};
                    use windows::Win32::UI::WindowsAndMessaging::{PostMessageW, WM_CLOSE};
                    for w in &wins {
                        hooks.status(&format!("Close {}", w.title));
                        let _ = unsafe { PostMessageW(Some(w.h()), WM_CLOSE, WPARAM(0), LPARAM(0)) };
                    }
                    Ok(format!("closed {} window(s) of {app}", wins.len()))
                }
            }
            Action::WaitOpened { timeout_ms } => {
                use std::sync::atomic::Ordering;
                if dry_run {
                    Ok("dry-run wait for the window".to_string())
                } else {
                    let end = std::time::Instant::now() + Duration::from_millis(*timeout_ms);
                    loop {
                        if takeover.is_killed() || takeover.is_paused() {
                            break Err("interrupted by user takeover".to_string());
                        }
                        if RAISE_COUNT.load(Ordering::Acquire) != raise_mark {
                            break Ok("window in front".to_string());
                        }
                        if std::time::Instant::now() >= end {
                            break Err("the window did not open in time".to_string());
                        }
                        std::thread::sleep(Duration::from_millis(40));
                    }
                }
            }
            Action::OpenApp { target } => {
                raise_mark = RAISE_COUNT.load(std::sync::atomic::Ordering::Acquire);
                open_target(target, extra_private, dry_run, takeover, hooks)
            }
            Action::LaunchApp { name, id } => {
                raise_mark = RAISE_COUNT.load(std::sync::atomic::Ordering::Acquire);
                let app = crate::apps::InstalledApp {
                    name: name.clone(),
                    id: id.clone(),
                };
                refuse_if_private(&app, extra_private).and_then(|()| {
                    if dry_run {
                        return Ok(format!("dry-run open {name}"));
                    }
                    hooks.status(&format!("Opening {name}"));
                    launch_and_raise(&app, extra_private)?;
                    Ok(format!("opened {name}"))
                })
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
    fn parses_full_micro_action_batch_and_rejects_overflows() {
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

        // M3 regression: out-of-range i32 coordinates must fail instead of wrapping.
        let bad = json!([{"kind": "click", "x": 4294967296i64, "y": 0, "normalized": false}]);
        assert!(parse_actions(&bad).is_err());

        // M3 regression: non-BMP emoji must not silently truncate to a random VK.
        assert!(vk_of("🔥").is_none());

        // H3 regression: middle button up must NOT include MOUSEEVENTF_MIDDLEDOWN.
        let (down, up) = mouse_buttons("middle").unwrap();
        assert_eq!(down, MOUSEEVENTF_MIDDLEDOWN);
        assert_eq!(up, MOUSEEVENTF_MIDDLEUP);
    }
}

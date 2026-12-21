//! Foreground-window activity log (inspired by OpenDive): gives the vision model a tiny text
//! timeline of recent window switches without uploading video, while strictly redacting
//! private/vault windows (including owned/child windows and lock screens).
//!
//! Driven by Windows' foreground-change event: it used to ask four times a second, all day,
//! with nothing going on; now it runs only when the window in front changes, and catches a
//! private window that was in front for less than a quarter second.

use crate::capture::is_session_locked;
use crate::ground::window_text;
use crate::privacy::PrivacyGuard;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;
use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::Accessibility::{HWINEVENTHOOK, SetWinEventHook, UnhookWinEvent};
use windows::Win32::UI::WindowsAndMessaging::{
    DispatchMessageW, EVENT_SYSTEM_FOREGROUND, GetForegroundWindow, GetMessageW, MSG, PostThreadMessageW,
    TranslateMessage, WINEVENT_OUTOFCONTEXT, WINEVENT_SKIPOWNPROCESS, WM_QUIT,
};

#[derive(Clone, Debug)]
struct ActivityEntry {
    at: Instant,
    label: String,
}

/// What the event callback writes to (it runs on the watcher thread, which owns this).
struct Sink {
    guard: PrivacyGuard,
    last_label: String,
    entries: Arc<Mutex<VecDeque<ActivityEntry>>>,
    saw_private: Arc<AtomicBool>,
}

thread_local! {
    static SINK: RefCell<Option<Sink>> = const { RefCell::new(None) };
}

impl Sink {
    fn note(&mut self, fg: HWND) {
        if fg.0.is_null() || is_session_locked() {
            return;
        }
        let label = if self.guard.is_hwnd_private(fg) {
            self.saw_private.store(true, Ordering::Release);
            "[private window]".to_string()
        } else {
            let t = window_text(fg);
            if t.trim().is_empty() { "(desktop)".to_string() } else { t.trim().chars().take(64).collect() }
        };
        if label == self.last_label {
            return;
        }
        self.last_label = label.clone();
        if let Ok(mut q) = self.entries.lock() {
            q.push_back(ActivityEntry { at: Instant::now(), label });
            while q.len() > 8 {
                q.pop_front();
            }
        }
    }
}

unsafe extern "system" fn on_foreground(
    _hook: HWINEVENTHOOK,
    _event: u32,
    hwnd: HWND,
    _id_object: i32,
    _id_child: i32,
    _thread: u32,
    _time: u32,
) {
    SINK.with(|s| {
        if let Some(sink) = s.borrow_mut().as_mut() {
            sink.note(hwnd);
        }
    });
}

pub struct ActivityWatcher {
    entries: Arc<Mutex<VecDeque<ActivityEntry>>>,
    saw_private: Arc<AtomicBool>,
    thread_id: Arc<std::sync::atomic::AtomicU32>,
    thread: Option<JoinHandle<()>>,
}

impl ActivityWatcher {
    pub fn start(extra_private: Vec<String>) -> Self {
        let entries = Arc::new(Mutex::new(VecDeque::with_capacity(12)));
        let saw_private = Arc::new(AtomicBool::new(false));
        let thread_id = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let (e2, p2, t2) = (entries.clone(), saw_private.clone(), thread_id.clone());

        let thread = std::thread::Builder::new()
            .name("clappy-watcher".into())
            .spawn(move || {
                let mut sink =
                    Sink { guard: PrivacyGuard::new(extra_private), last_label: String::new(), entries: e2, saw_private: p2 };
                sink.note(unsafe { GetForegroundWindow() });
                SINK.with(|s| *s.borrow_mut() = Some(sink));
                let hook = unsafe {
                    SetWinEventHook(
                        EVENT_SYSTEM_FOREGROUND,
                        EVENT_SYSTEM_FOREGROUND,
                        None,
                        Some(on_foreground),
                        0,
                        0,
                        WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS,
                    )
                };
                t2.store(unsafe { GetCurrentThreadId() }, Ordering::Release);
                let mut msg = MSG::default();
                while unsafe { GetMessageW(&mut msg, None, 0, 0) }.0 > 0 {
                    unsafe {
                        let _ = TranslateMessage(&msg);
                        DispatchMessageW(&msg);
                    }
                }
                if !hook.0.is_null() {
                    let _ = unsafe { UnhookWinEvent(hook) };
                }
                SINK.with(|s| *s.borrow_mut() = None);
            })
            .ok();

        Self { entries, saw_private, thread_id, thread }
    }

    /// Returns true (and resets the latch) if any private window came to foreground since last check.
    pub fn take_saw_private(&self) -> bool {
        self.saw_private.swap(false, Ordering::AcqRel)
    }

    /// Format the last few window transitions as a compact text block for the model.
    pub fn summary(&self) -> Option<String> {
        let q = self.entries.lock().ok()?;
        if q.is_empty() {
            return None;
        }
        let now = Instant::now();
        let mut out = String::from("Recent window activity:");
        for e in q.iter().rev().take(5).rev() {
            let secs = now.saturating_duration_since(e.at).as_secs();
            out.push_str(&format!("\n- {secs}s ago: {}", e.label));
        }
        Some(out)
    }
}

impl Drop for ActivityWatcher {
    fn drop(&mut self) {
        let Some(t) = self.thread.take() else { return };
        // The thread may still be starting: wait for its id (it is set before the loop).
        let end = Instant::now() + std::time::Duration::from_secs(2);
        loop {
            let id = self.thread_id.load(Ordering::Acquire);
            if id != 0 && unsafe { PostThreadMessageW(id, WM_QUIT, WPARAM(0), LPARAM(0)) }.is_ok() {
                let _ = t.join();
                return;
            }
            if Instant::now() > end || t.is_finished() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A window that comes to the front is in the timeline: run on a hidden desktop, it opens
    /// a console window there (`cargo test --lib watcher_live -- --ignored`).
    #[test]
    #[ignore]
    fn watcher_live() {
        use std::os::windows::process::CommandExt;
        let w = ActivityWatcher::start(Vec::new());
        std::thread::sleep(std::time::Duration::from_millis(200));
        // Passive: only watch what the user does for that many seconds, open nothing.
        if let Some(secs) = std::env::var("CLAPPY_WATCH_PASSIVE").ok().and_then(|v| v.parse().ok()) {
            std::thread::sleep(std::time::Duration::from_secs(secs));
            println!("{}", w.summary().unwrap_or_default());
            return;
        }
        let mut child = std::process::Command::new("cmd.exe")
            .args(["/k", "title clappy-watch-probe"])
            .creation_flags(0x10) // CREATE_NEW_CONSOLE
            .spawn()
            .unwrap();
        let end = Instant::now() + std::time::Duration::from_secs(5);
        let mut seen = None;
        while Instant::now() < end {
            if let Some(s) = w.summary()
                && s.contains("clappy-watch-probe")
            {
                seen = Some(s);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let _ = child.kill();
        println!("{seen:?}");
        assert!(seen.is_some(), "timeline: {:?}", w.summary());
    }

    #[test]
    fn starts_and_stops_at_once() {
        let t = Instant::now();
        let w = ActivityWatcher::start(Vec::new());
        drop(w);
        assert!(t.elapsed() < std::time::Duration::from_millis(500), "{:?}", t.elapsed());
    }
}

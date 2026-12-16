//! Lightweight 4 Hz background foreground-window activity log (inspired by OpenDive):
//! Gives the vision model a tiny text timeline of recent window switches without uploading video,
//! while strictly redacting private/vault windows (including owned/child windows and lock screens).

use crate::capture::is_session_locked;
use crate::ground::window_text;
use crate::privacy::PrivacyGuard;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;

#[derive(Clone, Debug)]
struct ActivityEntry {
    at: Instant,
    label: String,
}

pub struct ActivityWatcher {
    entries: Arc<Mutex<VecDeque<ActivityEntry>>>,
    saw_private: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl ActivityWatcher {
    pub fn start(extra_private: Vec<String>) -> Self {
        let entries = Arc::new(Mutex::new(VecDeque::with_capacity(12)));
        let saw_private = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let e2 = entries.clone();
        let p2 = saw_private.clone();
        let s2 = stop.clone();

        let thread = std::thread::Builder::new()
            .name("clappy-watcher".into())
            .spawn(move || {
                let mut priv_guard = PrivacyGuard::new(extra_private);
                let mut last_label = String::new();
                while !s2.load(Ordering::Acquire) {
                    if !is_session_locked() {
                        let fg = unsafe { GetForegroundWindow() };
                        if !fg.0.is_null() {
                            let label = if priv_guard.is_hwnd_private(fg) {
                                p2.store(true, Ordering::Release);
                                "[private window]".to_string()
                            } else {
                                let t = window_text(fg);
                                if t.trim().is_empty() {
                                    "(desktop)".to_string()
                                } else {
                                    t.trim().chars().take(64).collect()
                                }
                            };
                            if label != last_label {
                                last_label = label.clone();
                                if let Ok(mut q) = e2.lock() {
                                    q.push_back(ActivityEntry {
                                        at: Instant::now(),
                                        label,
                                    });
                                    while q.len() > 8 {
                                        q.pop_front();
                                    }
                                }
                            }
                        }
                    }
                    std::thread::sleep(Duration::from_millis(250));
                }
            })
            .ok();

        Self {
            entries,
            saw_private,
            stop,
            thread,
        }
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
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

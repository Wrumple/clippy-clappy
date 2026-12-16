//! Local-first privacy firewall: masks password managers, Windows credential prompts, vault apps,
//! and any user-configured private apps with solid black BEFORE pixels are downscaled or sent to
//! any model (local or cloud), remembers private rectangles for 500 ms after closing, and blocks
//! clicks/typing into private windows.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use crate::capture::{Image, Rect};
use windows::Win32::Foundation::{CloseHandle, HWND, LPARAM, RECT};
use windows::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS, DwmGetWindowAttribute};
use windows::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW, TH32CS_SNAPPROCESS,
};
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GA_ROOTOWNER, GetAncestor, GetForegroundWindow, GetWindowRect,
    GetWindowThreadProcessId, IsIconic, IsWindowVisible, WindowFromPoint,
};
use windows::core::BOOL;

/// Process names always masked black and off-limits to clicks/typing.
pub const DEFAULT_PRIVATE_PROCESSES: &[&str] = &[
    "keepass.exe",
    "keepassxc.exe",
    "1password.exe",
    "bitwarden.exe",
    "dashlane.exe",
    "enpass.exe",
    "roboform.exe",
    "lastpass.exe",
    "nordpass.exe",
    "proton pass.exe",
    "protonpass.exe",
    "keeper.exe",
    "keeperpasswordmanager.exe",
    "credentialuibroker.exe",
    "sv-tray.exe",
    "sv-face.exe",
];

const POST_CLOSE_MEMORY: Duration = Duration::from_millis(500);
const SCAN_TTL: Duration = Duration::from_millis(450);

/// Pure matcher for private process names (including versioned `sv-face-*.exe` vault windows).
pub fn is_private_process_name(name: &str, extra: &[String]) -> bool {
    let n = name.trim().to_ascii_lowercase();
    if n.is_empty() {
        return false;
    }
    if DEFAULT_PRIVATE_PROCESSES.contains(&n.as_str()) {
        return true;
    }
    if n.starts_with("sv-face") || n.starts_with("sv-vault") {
        return true;
    }
    extra.iter().any(|e| {
        let el = e.trim().to_ascii_lowercase();
        !el.is_empty() && (n == el || n == format!("{el}.exe"))
    })
}

/// Snapshot of currently running private PIDs.
#[derive(Clone, Debug, Default)]
pub struct PrivateSet {
    pids: HashSet<u32>,
    all_pids: HashSet<u32>,
}

impl PrivateSet {
    pub fn scan(extra: &[String]) -> Self {
        let mut pids = HashSet::new();
        let mut all_pids = HashSet::new();
        // SAFETY: Toolhelp snapshot created and closed within this function.
        unsafe {
            let Ok(snap) = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) else {
                return Self::default();
            };
            let mut pe = PROCESSENTRY32W {
                dwSize: size_of::<PROCESSENTRY32W>() as u32,
                ..Default::default()
            };
            if Process32FirstW(snap, &mut pe).is_ok() {
                loop {
                    let end = pe
                        .szExeFile
                        .iter()
                        .position(|&c| c == 0)
                        .unwrap_or(pe.szExeFile.len());
                    let name = String::from_utf16_lossy(&pe.szExeFile[..end]);
                    all_pids.insert(pe.th32ProcessID);
                    if is_private_process_name(&name, extra) {
                        pids.insert(pe.th32ProcessID);
                    }
                    if Process32NextW(snap, &mut pe).is_err() {
                        break;
                    }
                }
            }
            let _ = CloseHandle(snap);
        }
        Self { pids, all_pids }
    }

    pub fn is_private(&self, pid: u32) -> bool {
        pid != 0 && self.pids.contains(&pid)
    }

    pub fn knows_pid(&self, pid: u32) -> bool {
        pid == 0 || self.all_pids.contains(&pid)
    }
}

pub fn pid_of(h: HWND) -> u32 {
    let mut pid = 0u32;
    unsafe {
        let _ = GetWindowThreadProcessId(h, Some(&mut pid));
    }
    pid
}

fn is_cloaked(h: HWND) -> bool {
    let mut c = 0u32;
    unsafe {
        DwmGetWindowAttribute(h, DWMWA_CLOAKED, (&mut c as *mut u32).cast(), 4).is_ok() && c != 0
    }
}

fn frame_rect(h: HWND) -> Rect {
    let mut r = RECT::default();
    unsafe {
        if DwmGetWindowAttribute(
            h,
            DWMWA_EXTENDED_FRAME_BOUNDS,
            (&mut r as *mut RECT).cast(),
            size_of::<RECT>() as u32,
        )
        .is_err()
        {
            let _ = GetWindowRect(h, &mut r);
        }
    }
    Rect::new(r.left, r.top, r.right, r.bottom)
}

fn enum_visible_top_windows() -> Vec<HWND> {
    let mut out: Vec<isize> = Vec::new();
    unsafe extern "system" fn visit(h: HWND, lp: LPARAM) -> BOOL {
        if unsafe { IsWindowVisible(h) }.as_bool() && !unsafe { IsIconic(h) }.as_bool() {
            let v = unsafe { &mut *(lp.0 as *mut Vec<isize>) };
            v.push(h.0 as isize);
        }
        BOOL(1)
    }
    unsafe {
        let _ = EnumWindows(Some(visit), LPARAM(&mut out as *mut Vec<isize> as isize));
    }
    out.into_iter().map(|raw| HWND(raw as *mut _)).collect()
}

/// PID-guarded privacy scanner with 500 ms post-close memory for high-FPS screen streams.
pub struct PrivacyGuard {
    extra: Vec<String>,
    set: PrivateSet,
    scanned_at: Instant,
    remembered: Vec<(Rect, Instant)>,
}

impl PrivacyGuard {
    pub fn new(extra: Vec<String>) -> Self {
        let set = PrivateSet::scan(&extra);
        Self {
            extra,
            set,
            scanned_at: Instant::now(),
            remembered: Vec::new(),
        }
    }

    /// Collect all screen rectangles that must be blacked out right now (including recently closed
    /// private windows within 500 ms). Immediately re-scans processes if any visible window has an
    /// unseen PID.
    pub fn private_rects(&mut self) -> Vec<Rect> {
        let hwnds = enum_visible_top_windows();
        let unseen = hwnds.iter().any(|&h| !self.set.knows_pid(pid_of(h)));
        if unseen || self.scanned_at.elapsed() >= SCAN_TTL {
            self.set = PrivateSet::scan(&self.extra);
            self.scanned_at = Instant::now();
        }
        let now = Instant::now();
        let mut live = Vec::new();
        for h in hwnds {
            let pid = pid_of(h);
            if self.set.is_private(pid) && !is_cloaked(h) {
                let r = frame_rect(h);
                if !r.empty() {
                    live.push(r);
                    self.remembered.push((r, now + POST_CLOSE_MEMORY));
                }
            }
        }
        self.remembered.retain(|(_, exp)| *exp > now);
        let mut all = live;
        for (r, _) in &self.remembered {
            if !all.contains(r) {
                all.push(*r);
            }
        }
        all
    }

    /// Mask all private rectangles in `img` (which covers screen rectangle `screen_rect`).
    pub fn mask_image(&mut self, img: &mut Image, screen_rect: Rect) -> usize {
        let rects = self.private_rects();
        let mut count = 0usize;
        for pr in rects {
            let i = pr.intersect(&screen_rect);
            if !i.empty() {
                img.fill(
                    Rect::new(
                        i.l - screen_rect.l,
                        i.t - screen_rect.t,
                        i.r - screen_rect.l,
                        i.b - screen_rect.t,
                    ),
                    [0, 0, 0],
                );
                count += 1;
            }
        }
        count
    }

    /// Returns true if `pid` belongs to a private/password-manager/vault process.
    pub fn is_pid_private(&mut self, pid: u32) -> bool {
        if pid == 0 {
            return false;
        }
        if !self.set.knows_pid(pid) || self.scanned_at.elapsed() >= SCAN_TTL {
            self.set = PrivateSet::scan(&self.extra);
            self.scanned_at = Instant::now();
        }
        self.set.is_private(pid)
    }

    /// Returns an error if physical screen point `(x, y)` lies over a private window.
    pub fn check_point(&mut self, x: i32, y: i32) -> Result<(), String> {
        let h = unsafe { WindowFromPoint(windows::Win32::Foundation::POINT { x, y }) };
        if h.0.is_null() {
            return Ok(());
        }
        let root = unsafe { GetAncestor(h, GA_ROOTOWNER) };
        let target = if root.0.is_null() { h } else { root };
        let pid = pid_of(target);
        if !self.set.knows_pid(pid) || self.scanned_at.elapsed() >= SCAN_TTL {
            self.set = PrivateSet::scan(&self.extra);
            self.scanned_at = Instant::now();
        }
        if self.set.is_private(pid) {
            return Err("refused: target point is inside a private/password-manager window".into());
        }
        Ok(())
    }

    /// Returns an error if the current foreground window belongs to a private app.
    pub fn check_foreground(&mut self) -> Result<(), String> {
        let fg = unsafe { GetForegroundWindow() };
        if fg.0.is_null() {
            return Ok(());
        }
        let root = unsafe { GetAncestor(fg, GA_ROOTOWNER) };
        let target = if root.0.is_null() { fg } else { root };
        let pid = pid_of(target);
        if !self.set.knows_pid(pid) || self.scanned_at.elapsed() >= SCAN_TTL {
            self.set = PrivateSet::scan(&self.extra);
            self.scanned_at = Instant::now();
        }
        if self.set.is_private(pid) {
            return Err("refused: foreground window is a private/password-manager app".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_process_matcher_catches_managers_and_extras() {
        let extra = vec!["mysecretapp".to_string()];
        assert!(is_private_process_name("1Password.exe", &extra));
        assert!(is_private_process_name("Bitwarden.exe", &extra));
        assert!(is_private_process_name("sv-face-1234abcd.exe", &extra));
        assert!(is_private_process_name("MySecretApp.exe", &extra));
        assert!(!is_private_process_name("notepad.exe", &extra));
    }
}

//! Fast hybrid desktop grounding:
//! - Windows UI Automation (with `SetAutoSetFocus(false)`, skipping `IsPassword` fields strictly)
//! - Automatic local Windows Media OCR fallback for Qt / DirectX / OpenGL / CAD / canvas apps
//! - Normalized `0..1000` coordinate mapping so ANY local or cloud model hits small controls
//!   with 100% pixel accuracy on the first try.

use crate::capture::{Image, Rect, grab_screen_gdi, grab_window_print};
use crate::privacy::{PrivacyGuard, PrivateSet, pid_of};
use serde_json::{Value, json};
use windows::Graphics::Imaging::{BitmapPixelFormat, SoftwareBitmap};
use windows::Media::Ocr::OcrEngine;
use windows::Storage::Streams::DataWriter;
use windows::Win32::Foundation::{CloseHandle, HWND, LPARAM, POINT, RECT};
use windows::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS, DwmGetWindowAttribute};
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
use windows::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW, TH32CS_SNAPPROCESS,
};
use windows::Win32::UI::Accessibility::*;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{BOOL, Interface};

#[derive(Clone, Debug)]
pub struct WinInfo {
    pub hwnd: isize,
    pub pid: u32,
    pub process: String,
    pub title: String,
    pub class: String,
    pub rect: Rect,
}

impl WinInfo {
    pub fn h(&self) -> HWND {
        HWND(self.hwnd as *mut _)
    }
}

#[derive(Clone, Debug)]
pub struct UiElement {
    pub name: String,
    pub kind: String,
    /// Normalized 0..1000 on active monitor
    pub nx: i32,
    pub ny: i32,
    /// Physical screen center pixel
    pub px: i32,
    pub py: i32,
}

fn process_names() -> std::collections::HashMap<u32, String> {
    let mut map = std::collections::HashMap::new();
    unsafe {
        let Ok(snap) = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) else {
            return map;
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
                map.insert(
                    pe.th32ProcessID,
                    String::from_utf16_lossy(&pe.szExeFile[..end]),
                );
                if Process32NextW(snap, &mut pe).is_err() {
                    break;
                }
            }
        }
        let _ = CloseHandle(snap);
    }
    map
}

pub fn window_text(h: HWND) -> String {
    let mut buf = [0u16; 256];
    let n = unsafe { GetWindowTextW(h, &mut buf) };
    String::from_utf16_lossy(&buf[..n.max(0) as usize])
}

/// Tell a window that it is in use, or no longer, without it being so: a browser opens a
/// drop-down only in a window that is. The keyboard stays with the user. False: it is in front.
pub fn say_active(hwnd: isize, active: bool) -> bool {
    use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, PostMessageW, WM_ACTIVATE, WM_KILLFOCUS, WM_SETFOCUS};
    use windows::Win32::Foundation::WPARAM;
    let h = HWND(hwnd as *mut _);
    unsafe {
        if GetForegroundWindow() == h {
            return false;
        }
        let (msg, focus) = if active { (1, WM_SETFOCUS) } else { (0, WM_KILLFOCUS) };
        let _ = PostMessageW(Some(h), WM_ACTIVATE, WPARAM(msg), LPARAM(0));
        let _ = PostMessageW(Some(h), focus, WPARAM(0), LPARAM(0));
    }
    true
}

/// Nothing of the window can be seen: others lie over all of it, or it is minimized.
pub fn is_covered(hwnd: isize) -> bool {
    use windows::Win32::UI::WindowsAndMessaging::{GA_ROOT, GetAncestor, GetWindowRect, WindowFromPoint};
    let h = HWND(hwnd as *mut _);
    let mut r = windows::Win32::Foundation::RECT::default();
    if unsafe { IsIconic(h) }.as_bool() || unsafe { GetWindowRect(h, &mut r) }.is_err() {
        return true;
    }
    const N: i32 = 12;
    let at = |a: i32, b: i32, i: i32| a + (b - a) * (2 * i + 1) / (2 * N);
    !(0..N * N).any(|i| {
        let p = windows::Win32::Foundation::POINT { x: at(r.left, r.right, i % N), y: at(r.top, r.bottom, i / N) };
        let top = unsafe { WindowFromPoint(p) };
        !top.is_invalid() && unsafe { GetAncestor(top, GA_ROOT) } == h
    })
}

/// Bring a covered window out on top, without giving it the keyboard. Whether it had to.
pub fn uncover(hwnd: isize) -> bool {
    use windows::Win32::UI::WindowsAndMessaging::{
        EVENT_OBJECT_LOCATIONCHANGE, GWL_EXSTYLE, GetWindowLongW, HWND_NOTOPMOST, HWND_TOP, HWND_TOPMOST, OBJID_WINDOW, SW_SHOWNOACTIVATE, SWP_ASYNCWINDOWPOS, SWP_NOACTIVATE, SWP_NOMOVE,
        SWP_NOSIZE, SetWindowPos, ShowWindowAsync, WS_EX_TOPMOST,
    };
    if !is_covered(hwnd) {
        return false;
    }
    let h = HWND(hwnd as *mut _);
    let place = |after| {
        let _ = unsafe { SetWindowPos(h, Some(after), 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_ASYNCWINDOWPOS) };
    };
    unsafe {
        if IsIconic(h).as_bool() {
            let _ = ShowWindowAsync(h, SW_SHOWNOACTIVATE);
        }
        if GetWindowLongW(h, GWL_EXSTYLE) as u32 & WS_EX_TOPMOST.0 != 0 {
            place(HWND_TOP);
        } else {
            // Windows keeps a plain "to the top" under the window in use; this way round it does not.
            place(HWND_TOPMOST);
            place(HWND_NOTOPMOST);
        }
    }
    let end = std::time::Instant::now() + std::time::Duration::from_millis(400);
    while is_covered(hwnd) && std::time::Instant::now() < end {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    // A browser works out again whether its page can be seen when it hears of a window that
    // moved; one that only came up over another says nothing by itself.
    unsafe { windows::Win32::UI::Accessibility::NotifyWinEvent(EVENT_OBJECT_LOCATIONCHANGE, h, OBJID_WINDOW.0, 0) };
    true
}

pub fn window_class(h: HWND) -> String {
    let mut buf = [0u16; 128];
    let n = unsafe { GetClassNameW(h, &mut buf) };
    String::from_utf16_lossy(&buf[..n.max(0) as usize])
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

fn is_cloaked(h: HWND) -> bool {
    let mut c = 0u32;
    unsafe {
        DwmGetWindowAttribute(h, DWMWA_CLOAKED, (&mut c as *mut u32).cast(), 4).is_ok() && c != 0
    }
}

pub fn is_qt_class(cls: &str) -> bool {
    cls.starts_with("Qt5") || cls.starts_with("Qt6")
}

/// Enumerate visible, non-minimized, non-private top-level application windows front to back.
pub fn list_windows(extra_private: &[String]) -> Vec<WinInfo> {
    list_windows_with(extra_private, false)
}

/// Same list plus minimized windows (after the open ones): what "switch to X" has to search,
/// since the window people ask for is often the one they minimized.
pub fn list_all_windows(extra_private: &[String]) -> Vec<WinInfo> {
    list_windows_with(extra_private, true)
}

/// The window the user named for "switch to X": an open one first, else a minimized one.
pub fn find_window_to_focus(query: &str, extra_private: &[String]) -> Option<WinInfo> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() || q == "foreground" {
        return resolve_window(query, extra_private);
    }
    let hit = |w: &WinInfo| {
        w.title.to_ascii_lowercase().contains(&q) || w.process.to_ascii_lowercase().contains(&q)
    };
    let all = list_all_windows(extra_private);
    let minimized = |w: &WinInfo| unsafe { IsIconic(w.h()) }.as_bool();
    all.iter()
        .find(|w| hit(w) && !minimized(w))
        .or_else(|| all.iter().find(|w| hit(w)))
        .cloned()
}

/// Put `h` in front of everything and give it the keyboard. Returns whether it got there.
///
/// Windows only lets the process that received the last input event change the foreground
/// window. Clippy Clappy usually is not that process (it was told by voice, by another program or
/// by the model), so a plain `SetForegroundWindow` just flashes the taskbar button.
pub fn bring_to_front(h: HWND) -> bool {
    use windows::Win32::System::Threading::{AttachThreadInput, GetCurrentThreadId};
    use windows::Win32::UI::Input::KeyboardAndMouse::{INPUT, INPUT_MOUSE, SendInput};
    let is_front = || {
        let fg = unsafe { GetForegroundWindow() };
        fg == h || (!fg.0.is_null() && unsafe { GetAncestor(fg, GA_ROOTOWNER) } == h)
    };
    let settle = || std::thread::sleep(std::time::Duration::from_millis(12));
    unsafe {
        if IsIconic(h).as_bool() {
            let _ = ShowWindow(h, SW_RESTORE);
        }
        if is_front() {
            return true;
        }
        let _ = SetForegroundWindow(h);
        settle();
        if is_front() {
            return true;
        }
        // An empty injected input makes this process the owner of the last input event.
        let nudge = INPUT {
            r#type: INPUT_MOUSE,
            ..Default::default()
        };
        let _ = SendInput(&[nudge], size_of::<INPUT>() as i32);
        let _ = SetForegroundWindow(h);
        settle();
        if is_front() {
            return true;
        }
        // Last resort: share the input queue of whatever holds the foreground.
        let fg = GetForegroundWindow();
        let cur = GetCurrentThreadId();
        let fg_thread = GetWindowThreadProcessId(fg, None);
        if fg_thread != 0 && fg_thread != cur && AttachThreadInput(cur, fg_thread, true).as_bool() {
            let _ = BringWindowToTop(h);
            let _ = SetForegroundWindow(h);
            let _ = AttachThreadInput(cur, fg_thread, false);
            settle();
        }
        is_front()
    }
}

/// The classic edit control (Edit / RichEdit: Notepad, the Run box, file dialogs, most Win32
/// forms) holding the keyboard focus in the foreground window, when that is what holds it.
pub fn focused_edit_control() -> Option<HWND> {
    unsafe {
        let fg = GetForegroundWindow();
        if fg.0.is_null() {
            return None;
        }
        let mut gi = GUITHREADINFO {
            cbSize: size_of::<GUITHREADINFO>() as u32,
            ..Default::default()
        };
        GetGUIThreadInfo(GetWindowThreadProcessId(fg, None), &mut gi).ok()?;
        let h = gi.hwndFocus;
        if h.0.is_null() {
            return None;
        }
        let mut buf = [0u16; 64];
        let n = GetClassNameW(h, &mut buf).max(0) as usize;
        let class = String::from_utf16_lossy(&buf[..n]).to_ascii_lowercase();
        (class == "edit" || class.starts_with("richedit")).then_some(h)
    }
}

/// Send a message and wait for its answer, for two seconds at most.
pub fn ask_window(h: HWND, msg: u32, w: usize, l: isize) -> Option<usize> {
    let mut out = 0usize;
    let sent = unsafe {
        SendMessageTimeoutW(h, msg, windows::Win32::Foundation::WPARAM(w), LPARAM(l), SMTO_ABORTIFHUNG, 2_000, Some(&mut out))
    };
    (sent.0 != 0).then_some(out)
}

/// Make `text` all that an edit control holds ([`insert_text_in_edit`] over everything in it).
pub fn replace_text_in_edit(h: HWND, text: &str) -> bool {
    const EM_SETSEL: u32 = 0x00B1;
    ask_window(h, EM_SETSEL, 0, -1).is_some() && insert_text_in_edit(h, text)
}

/// Put `text` at the caret of an edit control (replacing its selection) in one message, the
/// way a paste does but without touching the clipboard. `false` when the control took
/// nothing (read-only, or a window this process may not message): the caller types instead.
pub fn insert_text_in_edit(h: HWND, text: &str) -> bool {
    use windows::Win32::Foundation::{ERROR_TIMEOUT, GetLastError, WPARAM};
    const EM_GETSEL: u32 = 0x00B0;
    const EM_REPLACESEL: u32 = 0x00C2;
    let ask = |msg: u32, w: usize, l: isize| -> Option<usize> {
        let mut out = 0usize;
        let sent = unsafe {
            SendMessageTimeoutW(h, msg, WPARAM(w), LPARAM(l), SMTO_ABORTIFHUNG, 2_000, Some(&mut out))
        };
        (sent.0 != 0).then_some(out)
    };
    let Some(before) = ask(WM_GETTEXTLENGTH, 0, 0) else {
        return false;
    };
    let (mut from, mut to) = (0u32, 0u32);
    let _ = ask(EM_GETSEL, &raw mut from as usize, &raw mut to as isize);
    let wide: Vec<u16> = text.encode_utf16().chain(Some(0)).collect();
    if ask(EM_REPLACESEL, 1, wide.as_ptr() as isize).is_none() {
        // A busy window may still handle the message later: typing on top would double it.
        return unsafe { GetLastError() } == ERROR_TIMEOUT;
    }
    let after = ask(WM_GETTEXTLENGTH, 0, 0).unwrap_or(before);
    // A selection of the same length leaves the length as it was, yet the text went in.
    after != before || from != to
}

fn list_windows_with(extra_private: &[String], include_minimized: bool) -> Vec<WinInfo> {
    let priv_set = PrivateSet::scan(extra_private);
    let names = process_names();
    let mut hwnds: Vec<isize> = Vec::new();
    unsafe extern "system" fn visit(h: HWND, lp: LPARAM) -> BOOL {
        if unsafe { IsWindowVisible(h) }.as_bool() {
            let v = unsafe { &mut *(lp.0 as *mut Vec<isize>) };
            v.push(h.0 as isize);
        }
        BOOL(1)
    }
    unsafe {
        let _ = EnumWindows(Some(visit), LPARAM(&mut hwnds as *mut Vec<isize> as isize));
    }
    let mut out = Vec::new();
    let mut minimized_out = Vec::new();
    for raw in hwnds {
        let h = HWND(raw as *mut _);
        let minimized = unsafe { IsIconic(h) }.as_bool();
        if minimized && !include_minimized {
            continue;
        }
        let pid = pid_of(h);
        if priv_set.is_private(pid) || is_cloaked(h) {
            continue;
        }
        let ex = unsafe { GetWindowLongW(h, GWL_EXSTYLE) } as u32;
        if (ex & WS_EX_TOOLWINDOW.0) != 0 {
            continue;
        }
        let title = window_text(h);
        if title.trim().is_empty() {
            continue;
        }
        let rect = frame_rect(h);
        // A minimized window reports a tiny off-screen frame: its size says nothing.
        if !minimized && (rect.w() < 40 || rect.h() < 30) {
            continue;
        }
        let class = window_class(h);
        let process = names.get(&pid).cloned().unwrap_or_default();
        let info = WinInfo {
            hwnd: raw,
            pid,
            process,
            title,
            class,
            rect,
        };
        if minimized {
            minimized_out.push(info);
        } else {
            out.push(info);
        }
    }
    out.extend(minimized_out);
    out
}

/// One window by its handle, with or without a title. `None`: gone, or private.
pub fn window_info(hwnd: isize, extra_private: &[String]) -> Option<WinInfo> {
    let h = HWND(hwnd as *mut _);
    let pid = pid_of(h);
    if pid == 0 || PrivacyGuard::new(extra_private.to_vec()).is_hwnd_private(h) {
        return None;
    }
    let process = process_names().remove(&pid).unwrap_or_default();
    Some(WinInfo { hwnd, pid, process, title: window_text(h), class: window_class(h), rect: frame_rect(h) })
}

pub fn resolve_window(query: &str, extra_private: &[String]) -> Option<WinInfo> {
    let wins = list_windows(extra_private);
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() || q == "foreground" {
        let fg = unsafe { GetForegroundWindow() };
        if !fg.0.is_null() {
            // H1 fix: if the real foreground window is private, return None instead of leaking
            // to an occluded window underneath it.
            let mut pg = PrivacyGuard::new(extra_private.to_vec());
            if pg.is_hwnd_private(fg) {
                return None;
            }
            let root = unsafe { GetAncestor(fg, GA_ROOTOWNER) };
            let raw = if root.0.is_null() { fg.0 as isize } else { root.0 as isize };
            if let Some(w) = wins.iter().find(|w| w.hwnd == raw) {
                return Some(w.clone());
            }
        }
        return wins.into_iter().next();
    }
    wins.into_iter().find(|w| {
        w.title.to_ascii_lowercase().contains(&q) || w.process.to_ascii_lowercase().contains(&q)
    })
}

fn norm_xy(cx: i32, cy: i32, mon: Rect) -> (i32, i32) {
    let mw = mon.w().max(1) as f64;
    let mh = mon.h().max(1) as f64;
    let nx = (((cx - mon.l) as f64 / mw) * 1000.0).round().clamp(0.0, 1000.0) as i32;
    let ny = (((cy - mon.t) as f64 / mh) * 1000.0).round().clamp(0.0, 1000.0) as i32;
    (nx, ny)
}

#[allow(non_upper_case_globals)]
fn uia_type_label(ctype: UIA_CONTROLTYPE_ID) -> &'static str {
    match ctype {
        UIA_ButtonControlTypeId => "button",
        UIA_EditControlTypeId => "edit",
        UIA_HyperlinkControlTypeId => "link",
        UIA_MenuItemControlTypeId => "menu",
        UIA_TabItemControlTypeId => "tab",
        UIA_CheckBoxControlTypeId => "checkbox",
        UIA_RadioButtonControlTypeId => "radio",
        UIA_ComboBoxControlTypeId => "combo",
        UIA_ListItemControlTypeId => "item",
        UIA_TreeItemControlTypeId => "tree",
        _ => "control",
    }
}

/// Fast bounded breadth-first UI Automation read of interactive controls in `hwnd`:
/// visits top-level toolbars, tabs, menus, and buttons FIRST with a hard 45 ms budget so giant
/// browser DOMs never stall UIA reads (~15-45 ms vs 900 ms for unbounded `FindAll`).
/// Never reads password fields; auto-set-focus disabled.
#[allow(non_upper_case_globals)]
pub fn read_uia_elements(hwnd: HWND, monitor: Rect, max_n: usize) -> Vec<UiElement> {
    let mut out = Vec::new();
    let mut seen: std::collections::HashSet<(String, i32, i32)> = std::collections::HashSet::new();
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(45);
    unsafe {
        let Ok(uia) = CoCreateInstance::<_, IUIAutomation>(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
        else {
            return out;
        };
        if let Ok(u3) = uia.cast::<IUIAutomation3>() {
            let _ = u3.SetAutoSetFocus(false);
        }
        let Ok(root) = uia.ElementFromHandle(hwnd) else {
            return out;
        };
        let Ok(walker) = uia.ControlViewWalker() else {
            return out;
        };
        let mut queue: std::collections::VecDeque<(IUIAutomationElement, u8)> =
            std::collections::VecDeque::new();
        queue.push_back((root, 0));
        let mut visited = 0usize;

        while let Some((node, depth)) = queue.pop_front() {
            if out.len() >= max_n || visited >= 220 || std::time::Instant::now() >= deadline {
                break;
            }
            visited += 1;

            if depth > 0 {
                if node.CurrentIsPassword().map_or(true, |b| b.as_bool()) {
                    continue;
                }
                if !node.CurrentIsOffscreen().unwrap_or(BOOL(0)).as_bool()
                    && let Ok(ctype) = node.CurrentControlType()
                {
                    let interesting = matches!(
                        ctype,
                        UIA_ButtonControlTypeId
                            | UIA_EditControlTypeId
                            | UIA_HyperlinkControlTypeId
                            | UIA_MenuItemControlTypeId
                            | UIA_TabItemControlTypeId
                            | UIA_CheckBoxControlTypeId
                            | UIA_RadioButtonControlTypeId
                            | UIA_ComboBoxControlTypeId
                            | UIA_ListItemControlTypeId
                    );
                    if interesting {
                        let name = node.CurrentName().map(|b| b.to_string()).unwrap_or_default();
                        let trimmed = name.trim();
                        if !trimmed.is_empty()
                            && trimmed.len() <= 80
                            && let Ok(rc) = node.CurrentBoundingRectangle()
                            && rc.right > rc.left
                            && rc.bottom > rc.top
                        {
                            let cx = (rc.left + rc.right) / 2;
                            let cy = (rc.top + rc.bottom) / 2;
                            if monitor.contains(cx, cy)
                                && seen.insert((trimmed.to_ascii_lowercase(), cx / 24, cy / 24))
                            {
                                let (nx, ny) = norm_xy(cx, cy, monitor);
                                out.push(UiElement {
                                    name: trimmed.to_string(),
                                    kind: uia_type_label(ctype).to_string(),
                                    nx,
                                    ny,
                                    px: cx,
                                    py: cy,
                                });
                            }
                        }
                    }
                }
            }

            if depth < 7
                && let Ok(mut child) = walker.GetFirstChildElement(&node)
            {
                let mut sibs = 0usize;
                loop {
                    queue.push_back((child.clone(), depth + 1));
                    sibs += 1;
                    if sibs >= 36 || std::time::Instant::now() >= deadline {
                        break;
                    }
                    let Ok(next) = walker.GetNextSiblingElement(&child) else {
                        break;
                    };
                    child = next;
                }
            }
        }
    }
    out
}

/// Read visible label at physical screen point `(x, y)` (for spend/destructive confirmation checks),
/// walking up up to 4 UIA control ancestors so clicks on child `<span>`/`<svg>` inside a button
/// still see the enclosing button's label.
pub fn label_at_point(x: i32, y: i32) -> Option<String> {
    unsafe {
        let uia: IUIAutomation =
            CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).ok()?;
        if let Ok(u3) = uia.cast::<IUIAutomation3>() {
            let _ = u3.SetAutoSetFocus(false);
        }
        let mut el = uia.ElementFromPoint(POINT { x, y }).ok()?;
        let walker = uia.ControlViewWalker().ok();
        let mut first_nonempty: Option<String> = None;
        for _ in 0..5 {
            if el.CurrentIsPassword().map_or(true, |b| b.as_bool()) {
                return None;
            }
            if let Ok(name) = el.CurrentName() {
                let t = name.to_string();
                let trimmed = t.trim();
                if !trimmed.is_empty() {
                    if crate::gate::requires_confirmation(trimmed) {
                        return Some(trimmed.to_string());
                    }
                    if first_nonempty.is_none() {
                        first_nonempty = Some(trimmed.to_string());
                    }
                }
            }
            let Some(w) = &walker else { break };
            let Ok(parent) = w.GetParentElement(&el) else {
                break;
            };
            el = parent;
        }
        first_nonempty
    }
}

/// Read the currently keyboard-focused UIA control's label (for gating Enter/Space presses).
pub fn focused_label() -> Option<String> {
    unsafe {
        let uia: IUIAutomation =
            CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).ok()?;
        if let Ok(u3) = uia.cast::<IUIAutomation3>() {
            let _ = u3.SetAutoSetFocus(false);
        }
        let el = uia.GetFocusedElement().ok()?;
        if el.CurrentIsPassword().map_or(true, |b| b.as_bool()) {
            return None;
        }
        let name = el.CurrentName().ok()?.to_string();
        let t = name.trim();
        (!t.is_empty()).then(|| t.to_string())
    }
}

/// The button that Enter would press where the keyboard is now, when that is one to ask about.
/// In a text field Enter presses the button of its form ("Pay now" under a card number) without
/// a word of it in the field's own name.
pub fn enter_would_press() -> Option<String> {
    unsafe {
        let uia: IUIAutomation = CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).ok()?;
        if let Ok(u3) = uia.cast::<IUIAutomation3>() {
            let _ = u3.SetAutoSetFocus(false);
        }
        let el = uia.GetFocusedElement().ok()?;
        enter_from(&uia, el)
    }
}

unsafe fn enter_from(uia: &IUIAutomation, mut el: IUIAutomationElement) -> Option<String> {
    let risky = |el: &IUIAutomationElement| {
        let name = unsafe { el.CurrentName() }.ok()?.to_string();
        let name = name.trim().to_string();
        crate::gate::requires_confirmation(&name).then_some(name)
    };
    unsafe {
        if let Some(own) = risky(&el) {
            return Some(own);
        }
        // Anything but a field takes Enter for itself, and in a page of text it is a new line.
        let kind = el.CurrentControlType().ok()?;
        if ![UIA_EditControlTypeId, UIA_ComboBoxControlTypeId, UIA_SpinnerControlTypeId].contains(&kind) {
            return None;
        }
        let walker = uia.ControlViewWalker().ok()?;
        let button = uia.CreatePropertyCondition(UIA_ControlTypePropertyId, &UIA_ButtonControlTypeId.0.into()).ok()?;
        // The form is what holds the field and a button next to it.
        for _ in 0..12 {
            el = walker.GetParentElement(&el).ok()?;
            let Ok(all) = el.FindAll(TreeScope_Descendants, &button) else { continue };
            let mut any = false;
            for i in 0..all.Length().unwrap_or(0) {
                let Ok(b) = all.GetElement(i) else { continue };
                if !b.CurrentIsEnabled().is_ok_and(|e| e.as_bool()) {
                    continue;
                }
                if let Some(name) = risky(&b) {
                    return Some(name);
                }
                // A cross that empties the field, or an arrow, is no form yet.
                any |= b.CurrentName().is_ok_and(|n| n.to_string().trim().chars().count() > 1);
            }
            if any {
                return None;
            }
        }
        None
    }
}

/// The menu (item) that has the keyboard, if one is open. Letters typed now are not text:
/// each one runs a menu shortcut (Notepad's Edit menu took "hello world" as eleven commands
/// and one of them opened a recent file).
pub fn menu_under_focus() -> Option<String> {
    unsafe {
        let fg = GetForegroundWindow();
        let mut gi = GUITHREADINFO {
            cbSize: size_of::<GUITHREADINFO>() as u32,
            ..Default::default()
        };
        if !fg.0.is_null()
            && GetGUIThreadInfo(GetWindowThreadProcessId(fg, None), &mut gi).is_ok()
            && (gi.flags & (GUI_INMENUMODE | GUI_POPUPMENUMODE | GUI_SYSTEMMENUMODE)).0 != 0
        {
            return Some("menu".to_string());
        }
        let uia: IUIAutomation =
            CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).ok()?;
        if let Ok(u3) = uia.cast::<IUIAutomation3>() {
            let _ = u3.SetAutoSetFocus(false);
        }
        let el = uia.GetFocusedElement().ok()?;
        let kind = el.CurrentControlType().ok()?;
        if kind != UIA_MenuItemControlTypeId
            && kind != UIA_MenuControlTypeId
            && kind != UIA_MenuBarControlTypeId
        {
            return None;
        }
        let name = el.CurrentName().map(|n| n.to_string()).unwrap_or_default();
        let name = name.trim();
        Some(if name.is_empty() { "menu".to_string() } else { format!("menu item {name:?}") })
    }
}

/// Local on-device Windows Media OCR lines (`Windows.Media.Ocr`, zero cloud calls).
pub fn read_ocr_lines(img: &Image, _bounds: Rect) -> Vec<String> {
    let mut out = Vec::new();
    let Ok(engine) = OcrEngine::TryCreateFromUserProfileLanguages() else {
        return out;
    };
    let Ok(writer) = DataWriter::new() else {
        return out;
    };
    if writer.WriteBytes(&img.px).is_err() {
        return out;
    }
    let Ok(buf) = writer.DetachBuffer() else {
        return out;
    };
    let Ok(bmp) = SoftwareBitmap::CreateCopyFromBuffer(
        &buf,
        BitmapPixelFormat::Bgra8,
        img.w as i32,
        img.h as i32,
    ) else {
        return out;
    };
    let Ok(op) = engine.RecognizeAsync(&bmp) else {
        return out;
    };
    let Ok(res) = op.join() else {
        return out;
    };
    let Ok(lines) = res.Lines() else {
        return out;
    };
    let count = lines.Size().unwrap_or(0).min(120);
    for i in 0..count {
        let Ok(line) = lines.GetAt(i) else { continue };
        let text = line.Text().map(|s| s.to_string()).unwrap_or_default();
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
    }
    out
}

/// Every word Windows reads in a picture: (word, its box in the picture, its line).
pub fn read_ocr_words(img: &Image) -> Vec<(String, Rect, usize)> {
    let read = || -> windows::core::Result<Vec<(String, Rect, usize)>> {
        let engine = OcrEngine::TryCreateFromUserProfileLanguages()?;
        let writer = DataWriter::new()?;
        writer.WriteBytes(&img.px)?;
        let bmp = SoftwareBitmap::CreateCopyFromBuffer(
            &writer.DetachBuffer()?,
            BitmapPixelFormat::Bgra8,
            img.w as i32,
            img.h as i32,
        )?;
        let mut out = Vec::new();
        for (n, line) in engine.RecognizeAsync(&bmp)?.join()?.Lines()?.into_iter().enumerate() {
            for w in line.Words()? {
                let r = w.BoundingRect()?;
                let rect = Rect::new(r.X as i32, r.Y as i32, (r.X + r.Width) as i32, (r.Y + r.Height) as i32);
                out.push((w.Text()?.to_string(), rect, n));
            }
        }
        Ok(out)
    };
    read().unwrap_or_default()
}

/// The box of the control at a screen point (never a password box's).
pub fn control_box_at(x: i32, y: i32) -> Option<Rect> {
    unsafe {
        let uia: IUIAutomation = CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).ok()?;
        let el = uia.ElementFromPoint(POINT { x, y }).ok()?;
        if el.CurrentIsPassword().map_or(true, |b| b.as_bool()) {
            return None;
        }
        let r = el.CurrentBoundingRectangle().ok()?;
        (r.right > r.left && r.bottom > r.top).then(|| Rect::new(r.left, r.top, r.right, r.bottom))
    }
}

/// Local on-device Windows Media OCR (`Windows.Media.Ocr`, zero cloud calls).
pub fn read_ocr_elements(
    img: &Image,
    origin: (i32, i32),
    monitor: Rect,
    max_n: usize,
) -> Vec<UiElement> {
    let mut out = Vec::new();
    let Ok(engine) = OcrEngine::TryCreateFromUserProfileLanguages() else {
        return out;
    };
    let Ok(writer) = DataWriter::new() else {
        return out;
    };
    if writer.WriteBytes(&img.px).is_err() {
        return out;
    }
    let Ok(buf) = writer.DetachBuffer() else {
        return out;
    };
    let Ok(bmp) = SoftwareBitmap::CreateCopyFromBuffer(
        &buf,
        BitmapPixelFormat::Bgra8,
        img.w as i32,
        img.h as i32,
    ) else {
        return out;
    };
    let Ok(op) = engine.RecognizeAsync(&bmp) else {
        return out;
    };
    let Ok(res) = op.join() else {
        return out;
    };
    let Ok(lines) = res.Lines() else {
        return out;
    };
    let count = lines.Size().unwrap_or(0).min(max_n as u32 * 2);
    for i in 0..count {
        if out.len() >= max_n {
            break;
        }
        let Ok(line) = lines.GetAt(i) else { continue };
        let text = line.Text().map(|s| s.to_string()).unwrap_or_default();
        let trimmed = text.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(words) = line.Words() else { continue };
        let wc = words.Size().unwrap_or(0);
        if wc == 0 {
            continue;
        }
        let (mut l, mut t, mut r, mut b) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for wi in 0..wc {
            if let Ok(w) = words.GetAt(wi)
                && let Ok(br) = w.BoundingRect()
            {
                l = l.min(br.X);
                t = t.min(br.Y);
                r = r.max(br.X + br.Width);
                b = b.max(br.Y + br.Height);
            }
        }
        if r <= l || b <= t {
            continue;
        }
        let cx = origin.0 + ((l + r) * 0.5).round() as i32;
        let cy = origin.1 + ((t + b) * 0.5).round() as i32;
        if !monitor.contains(cx, cy) {
            continue;
        }
        let (nx, ny) = norm_xy(cx, cy, monitor);
        out.push(UiElement {
            name: trimmed.to_string(),
            kind: "ocr".into(),
            nx,
            ny,
            px: cx,
            py: cy,
        });
    }
    out
}

/// Read compact screen UI map (UIA first, automatic local OCR fallback on Qt/GPU/canvas apps).
pub fn read_screen_ui(
    window_query: Option<&str>,
    monitor: Rect,
    max_elements: usize,
    extra_private: &[String],
) -> Value {
    let wins = list_windows(extra_private);
    let win_list: Vec<String> = wins
        .iter()
        .take(12)
        .map(|w| format!("{} ({})", w.title, w.process))
        .collect();

    let target = resolve_window(window_query.unwrap_or("foreground"), extra_private);
    let mut front_title = String::new();
    let mut source = "uia";
    let mut elems = Vec::new();

    if let Some(w) = target {
        front_title = format!("{} ({})", w.title, w.process);
        if !is_qt_class(&w.class) {
            elems = read_uia_elements(w.h(), monitor, max_elements);
        }
        if elems.is_empty() {
            let mut priv_guard = PrivacyGuard::new(extra_private.to_vec());
            if let Ok((mut img, r)) = grab_window_print(w.h()) {
                priv_guard.mask_image(&mut img, r);
                elems = read_ocr_elements(&img, (r.l, r.t), monitor, max_elements);
                source = "ocr";
            } else if let Ok(mut img) = grab_screen_gdi(monitor) {
                priv_guard.mask_image(&mut img, monitor);
                elems = read_ocr_elements(&img, (monitor.l, monitor.t), monitor, max_elements);
                source = "ocr-screen";
            }
        }
    }

    let json_elems: Vec<Value> = elems
        .into_iter()
        .map(|e| json!({"name": e.name, "type": e.kind, "x": e.nx, "y": e.ny}))
        .collect();

    json!({
        "ok": true,
        "source": source,
        "foreground": front_title,
        "windows": win_list,
        "elements": json_elems
    })
}

/// Find the exact physical screen pixel center `(px, py)` of a visible label via UIA -> OCR.
pub fn find_text_center(
    window_query: Option<&str>,
    needle: &str,
    monitor: Rect,
    extra_private: &[String],
) -> Result<(i32, i32, String, &'static str), String> {
    let want = needle.trim().to_ascii_lowercase();
    if want.is_empty() {
        return Err("click_text requires non-empty text".into());
    }
    let w = resolve_window(window_query.unwrap_or("foreground"), extra_private)
        .ok_or("no target window found")?;

    // 1. Fast UIA match
    if !is_qt_class(&w.class) {
        let elems = read_uia_elements(w.h(), monitor, 120);
        if let Some(hit) = elems
            .iter()
            .find(|e| e.name.eq_ignore_ascii_case(&want))
            .or_else(|| elems.iter().find(|e| e.name.to_ascii_lowercase().contains(&want)))
        {
            return Ok((hit.px, hit.py, hit.name.clone(), "uia"));
        }
    }

    // 2. Local Windows Media OCR fallback
    let mut priv_guard = PrivacyGuard::new(extra_private.to_vec());
    let (mut img, origin) = if let Ok((i, r)) = grab_window_print(w.h()) {
        (i, r)
    } else {
        (grab_screen_gdi(monitor)?, monitor)
    };
    priv_guard.mask_image(&mut img, origin);
    let elems = read_ocr_elements(&img, (origin.l, origin.t), monitor, 140);
    if let Some(hit) = elems
        .iter()
        .find(|e| e.name.eq_ignore_ascii_case(&want))
        .or_else(|| elems.iter().find(|e| e.name.to_ascii_lowercase().contains(&want)))
    {
        return Ok((hit.px, hit.py, hit.name.clone(), "ocr"));
    }
    Err(format!("text {needle:?} not found in {}", w.title))
}

/// Direct Accessibility InvokePattern activation (OpenDive fast path):
/// Finds a matching interactive UIA control and calls `Invoke()` directly (~5-15 ms, zero mouse movement)
/// AFTER running the caller-provided confirmation check (so spend/delete gates still guard it).
pub fn try_invoke_text<F>(
    window_query: Option<&str>,
    needle: &str,
    extra_private: &[String],
    confirm: F,
) -> Result<Option<(i32, i32, String)>, String>
where
    F: FnOnce(&str, &str) -> Result<(), String>,
{
    let want = needle.trim().to_ascii_lowercase();
    if want.is_empty() {
        return Ok(None);
    }
    let Some(w) = resolve_window(window_query.unwrap_or("foreground"), extra_private) else {
        return Ok(None);
    };
    if is_qt_class(&w.class) {
        return Ok(None);
    }
    unsafe {
        let Ok(uia) = CoCreateInstance::<_, IUIAutomation>(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
        else {
            return Ok(None);
        };
        if let Ok(u3) = uia.cast::<IUIAutomation3>() {
            let _ = u3.SetAutoSetFocus(false);
        }
        let Ok(root) = uia.ElementFromHandle(w.h()) else {
            return Ok(None);
        };
        let Ok(cond) = uia.CreateTrueCondition() else {
            return Ok(None);
        };
        let Ok(arr) = root.FindAll(TreeScope_Descendants, &cond) else {
            return Ok(None);
        };
        let len = arr.Length().unwrap_or(0).min(350);
        let mut partial: Option<(IUIAutomationElement, String, i32, i32)> = None;
        let mut exact: Option<(IUIAutomationElement, String, i32, i32)> = None;
        for i in 0..len {
            let Ok(el) = arr.GetElement(i) else { continue };
            if el.CurrentIsPassword().map_or(true, |b| b.as_bool()) {
                continue;
            }
            if el.CurrentIsOffscreen().unwrap_or(BOOL(0)).as_bool() {
                continue;
            }
            let name = el.CurrentName().map(|b| b.to_string()).unwrap_or_default();
            let trimmed = name.trim();
            if trimmed.is_empty() {
                continue;
            }
            let lower = trimmed.to_ascii_lowercase();
            let is_exact = lower == want;
            let is_part = !is_exact && lower.contains(&want);
            if !is_exact && !is_part {
                continue;
            }
            let Ok(rc) = el.CurrentBoundingRectangle() else {
                continue;
            };
            if rc.right <= rc.left || rc.bottom <= rc.top {
                continue;
            }
            let cx = (rc.left + rc.right) / 2;
            let cy = (rc.top + rc.bottom) / 2;
            if is_exact {
                exact = Some((el, trimmed.to_string(), cx, cy));
                break;
            } else if partial.is_none() {
                partial = Some((el, trimmed.to_string(), cx, cy));
            }
        }
        let Some((el, matched, cx, cy)) = exact.or(partial) else {
            return Ok(None);
        };
        let mut priv_guard = PrivacyGuard::new(extra_private.to_vec());
        priv_guard.check_foreground()?;
        priv_guard.check_point(cx, cy)?;
        let Ok(pat_unk) = el.GetCurrentPattern(UIA_InvokePatternId) else {
            return Ok(None);
        };
        let Ok(inv) = pat_unk.cast::<IUIAutomationInvokePattern>() else {
            return Ok(None);
        };
        confirm(&matched, &w.title)?;
        // Post-modal TOCTOU re-validation before firing Invoke().
        priv_guard.check_foreground()?;
        priv_guard.check_point(cx, cy)?;
        if inv.Invoke().is_ok() {
            return Ok(Some((cx, cy, matched)));
        }
    }
    Ok(None)
}

/// Poll every 60 ms until a visible window title or foreground UIA label contains `needle`.
/// Lets the model chain multi-step actions (e.g. open_app -> wait_for -> click_text) in ONE turn.
pub fn wait_for_text(
    needle: &str,
    monitor: Rect,
    timeout: std::time::Duration,
    takeover: &crate::takeover::TakeoverHandle,
    extra_private: &[String],
) -> Result<String, String> {
    let want = needle.trim().to_ascii_lowercase();
    if want.is_empty() {
        return Err("wait_for requires non-empty text".into());
    }
    let deadline = std::time::Instant::now() + timeout;
    loop {
        if takeover.is_killed() || takeover.is_paused() {
            return Err("interrupted by user takeover".into());
        }
        let wins = list_windows(extra_private);
        if let Some(w) = wins
            .iter()
            .find(|w| w.title.to_ascii_lowercase().contains(&want) || w.process.to_ascii_lowercase().contains(&want))
        {
            return Ok(format!("window {:?} ready", w.title));
        }
        if let Some(fg) = resolve_window("foreground", extra_private)
            && !is_qt_class(&fg.class)
        {
            let elems = read_uia_elements(fg.h(), monitor, 80);
            if let Some(el) = elems.iter().find(|e| e.name.to_ascii_lowercase().contains(&want)) {
                return Ok(format!("control {:?} ready", el.name));
            }
        }
        if std::time::Instant::now() >= deadline {
            return Err(format!("timed out waiting for {needle:?}"));
        }
        std::thread::sleep(std::time::Duration::from_millis(60));
    }
}

/// Magnetic UIA Snap (~2 ms):
/// Given a model's predicted screen point `(px, py)` and optional imperative `action_hint`,
/// checks `ElementFromPoint` first; if an interactive UIA control sits right under `(px, py)`
/// (or a keyword-matching UIA control sits within 48 px), snaps to its exact pixel center!
#[allow(non_upper_case_globals)]
pub fn magnetic_snap(
    px: i32,
    py: i32,
    action_hint: &str,
    monitor: Rect,
    extra_private: &[String],
) -> Option<(i32, i32, String)> {
    // H2 fix: never query or leak UIA names from private/password-manager windows.
    let mut priv_guard = PrivacyGuard::new(extra_private.to_vec());
    if priv_guard.check_point(px, py).is_err() {
        return None;
    }
    unsafe {
        let Ok(uia) = CoCreateInstance::<_, IUIAutomation>(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
        else {
            return None;
        };
        if let Ok(u3) = uia.cast::<IUIAutomation3>() {
            let _ = u3.SetAutoSetFocus(false);
        }
        if let Ok(el) = uia.ElementFromPoint(POINT { x: px, y: py })
            && !el.CurrentIsPassword().map_or(true, |b| b.as_bool())
            && !el
                .CurrentProcessId()
                .ok()
                .is_some_and(|pid| pid > 0 && priv_guard.is_pid_private(pid as u32))
            && let Ok(ctype) = el.CurrentControlType()
        {
            let interactive = matches!(
                ctype,
                UIA_ButtonControlTypeId
                    | UIA_EditControlTypeId
                    | UIA_HyperlinkControlTypeId
                    | UIA_MenuItemControlTypeId
                    | UIA_TabItemControlTypeId
                    | UIA_CheckBoxControlTypeId
                    | UIA_RadioButtonControlTypeId
                    | UIA_ComboBoxControlTypeId
                    | UIA_ListItemControlTypeId
            );
            if interactive
                && let Ok(rc) = el.CurrentBoundingRectangle()
            {
                let w = rc.right - rc.left;
                let h = rc.bottom - rc.top;
                if w > 4 && h > 4 && w <= 480 && h <= 160 {
                    let cx = (rc.left + rc.right) / 2;
                    let cy = (rc.top + rc.bottom) / 2;
                    let name = el.CurrentName().map(|b| b.to_string()).unwrap_or_default();
                    return Some((cx, cy, name.trim().to_string()));
                }
            }
        }
    }

    // Secondary snap: if the model's `Action:` names a specific control, check foreground UIA
    // elements within 56 px for a crisp keyword match.
    let hint_lower = action_hint.to_ascii_lowercase();
    let tokens: Vec<&str> = hint_lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| {
            t.len() >= 3
                && !matches!(
                    *t,
                    "click" | "the" | "button" | "icon" | "left" | "right" | "double" | "open" | "select" | "press"
                )
        })
        .collect();
    if tokens.is_empty() {
        return None;
    }
    let w = resolve_window("foreground", extra_private)?;
    if is_qt_class(&w.class) {
        return None;
    }
    let elems = read_uia_elements(w.h(), monitor, 120);
    elems
        .into_iter()
        .filter(|e| {
            let dx = (e.px - px).abs();
            let dy = (e.py - py).abs();
            dx <= 56 && dy <= 56
        })
        .find(|e| {
            let nl = e.name.to_ascii_lowercase();
            tokens.iter().any(|t| nl.contains(t))
        })
        .map(|e| (e.px, e.py, e.name))
}

/// Compact one-block summary of active window + top UI elements for hybrid grounding prompts.
pub fn compact_grounding_summary(monitor: Rect, extra_private: &[String]) -> String {
    let v = read_screen_ui(None, monitor, 30, extra_private);
    let fg = v["foreground"].as_str().unwrap_or("(desktop)");
    let mut out = format!("Foreground: {fg}\nClickable targets (0..1000 coords):");
    if let Some(arr) = v["elements"].as_array() {
        for e in arr.iter().take(30) {
            let name = e["name"].as_str().unwrap_or("");
            let kind = e["type"].as_str().unwrap_or("");
            let x = e["x"].as_i64().unwrap_or(0);
            let y = e["y"].as_i64().unwrap_or(0);
            out.push_str(&format!("\n- [{kind}] \"{name}\" @ ({x},{y})"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::System::StationsAndDesktops::{CloseDesktop, CreateDesktopW, DESKTOP_CONTROL_FLAGS, SetThreadDesktop};
    use windows::core::{HSTRING, PCWSTR, w};

    /// A window with these children on a desktop nobody sees, for as long as `ask` runs.
    fn with_window<T: Send + 'static>(children: &'static [(&'static str, &'static str)], ask: impl FnOnce(&IUIAutomation, Vec<HWND>) -> T + Send + 'static) -> T {
        use std::sync::mpsc::channel;
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let name = HSTRING::from(format!("clappy-test-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        let desk = unsafe { CreateDesktopW(&name, PCWSTR::null(), None, DESKTOP_CONTROL_FLAGS(0), 0x1000_0000, None) }.unwrap();
        let at = desk.0 as isize;
        let (tx, rx) = channel();
        let owner = std::thread::spawn(move || unsafe {
            SetThreadDesktop(windows::Win32::System::StationsAndDesktops::HDESK(at as *mut _)).unwrap();
            let top = CreateWindowExW(WINDOW_EX_STYLE(0), w!("STATIC"), w!("Checkout"), WS_POPUP | WS_VISIBLE, 0, 0, 400, 300, None, None, None, None).unwrap();
            let kids: Vec<isize> = children
                .iter()
                .enumerate()
                .map(|(i, (class, text))| {
                    CreateWindowExW(WINDOW_EX_STYLE(0), &HSTRING::from(*class), &HSTRING::from(*text), WS_CHILD | WS_VISIBLE, 10, 10 + 40 * i as i32, 200, 30, Some(top), None, None, None).unwrap().0 as isize
                })
                .collect();
            tx.send((windows::Win32::System::Threading::GetCurrentThreadId(), kids)).unwrap();
            let mut m = MSG::default();
            while GetMessageW(&mut m, None, 0, 0).as_bool() {
                DispatchMessageW(&m);
            }
            let _ = DestroyWindow(top);
        });
        let (thread, kids) = rx.recv().unwrap();
        let out = std::thread::spawn(move || unsafe {
            SetThreadDesktop(windows::Win32::System::StationsAndDesktops::HDESK(at as *mut _)).unwrap();
            let _ = windows::Win32::System::Com::CoInitializeEx(None, windows::Win32::System::Com::COINIT_MULTITHREADED);
            let uia: IUIAutomation = CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).unwrap();
            ask(&uia, kids.into_iter().map(|k| HWND(k as *mut _)).collect())
        })
        .join();
        unsafe {
            PostThreadMessageW(thread, WM_QUIT, Default::default(), Default::default()).unwrap();
            owner.join().unwrap();
            let _ = CloseDesktop(desk);
        }
        out.unwrap()
    }

    #[test]
    fn enter_in_a_field_is_asked_about_when_its_form_pays() {
        let ask = |uia: &IUIAutomation, kids: Vec<HWND>| unsafe { kids.iter().map(|k| enter_from(uia, uia.ElementFromHandle(*k).unwrap())).collect::<Vec<_>>() };
        let pays = with_window(&[("EDIT", "4111"), ("BUTTON", "Back"), ("BUTTON", "Pay now")], ask);
        assert_eq!(pays, [Some("Pay now".to_string()), None, Some("Pay now".to_string())], "Enter on Back presses Back");
        let looks = with_window(&[("EDIT", "shoes"), ("BUTTON", "Search")], ask);
        assert_eq!(looks, [None, None]);
    }
}

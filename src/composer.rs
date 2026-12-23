//! Pure-Win32 global-hotkey floating command bar (`Ctrl+Alt+Space`):
//! - Zero Electron / zero WebView2 (<3 ms pop-up, ~0 MB extra RAM)
//! - Excluded from screen capture (`WDA_EXCLUDEFROMCAPTURE`) so the vision model never sees it
//! - Rounded dark Windows 11 native frame (`DWMWA_WINDOW_CORNER_PREFERENCE` + `DWMWA_USE_IMMERSIVE_DARK_MODE`)
//! - Press Enter to send a task or live steering update mid-run; Esc hides immediately.
//! - Up / Down bring back earlier commands; Ctrl+Backspace deletes a word; Ctrl+A selects all.

use crate::capture::Rect;
use std::cell::{Cell, RefCell};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::Graphics::Dwm::{
    DWM_WINDOW_CORNER_PREFERENCE, DWMWA_USE_IMMERSIVE_DARK_MODE, DWMWA_WINDOW_CORNER_PREFERENCE,
    DWMWCP_ROUND, DwmSetWindowAttribute,
};
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{AttachThreadInput, GetCurrentThreadId};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    HOT_KEY_MODIFIERS, MOD_ALT, MOD_CONTROL, MOD_SHIFT, RegisterHotKey, SetFocus,
    UnregisterHotKey, VK_DOWN, VK_ESCAPE, VK_K, VK_RETURN, VK_SPACE, VK_UP,
};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::PCWSTR;

const HOTKEY_ID: i32 = 0x4343;
const EDIT_ID: usize = 1001;
const WM_APP_CLOSE: u32 = WM_APP + 1;

struct ComposerState {
    edit: HWND,
    bg_brush: HBRUSH,
    tx: mpsc::Sender<String>,
    orig_edit_proc: isize,
    shown_at: Cell<Option<Instant>>,
    last_target: std::sync::Arc<std::sync::atomic::AtomicIsize>,
    history: RefCell<History>,
}

/// Commands sent this session, for Up / Down: "again, but in the other window" is one key
/// and an edit, not retyping the whole sentence.
#[derive(Default)]
struct History {
    sent: Vec<String>,
    /// Index into `sent` being shown; `None` = the line being written.
    at: Option<usize>,
    /// What was in the box before Up was first pressed.
    draft: String,
}

impl History {
    const MAX: usize = 100;

    fn push(&mut self, text: &str) {
        self.at = None;
        self.draft.clear();
        if self.sent.last().is_some_and(|l| l == text) {
            return;
        }
        self.sent.retain(|l| l != text);
        self.sent.push(text.to_string());
        if self.sent.len() > Self::MAX {
            self.sent.remove(0);
        }
    }

    /// Up: the command before the one shown. `None` = nothing older.
    fn older(&mut self, current: &str) -> Option<&str> {
        let next = match self.at {
            None if self.sent.is_empty() => return None,
            None => {
                self.draft = current.to_string();
                self.sent.len() - 1
            }
            Some(0) => return None,
            Some(i) => i - 1,
        };
        self.at = Some(next);
        Some(&self.sent[next])
    }

    /// Down: the command after the one shown, then the line that was being written.
    fn newer(&mut self) -> Option<&str> {
        let i = self.at?;
        if i + 1 < self.sent.len() {
            self.at = Some(i + 1);
            Some(&self.sent[i + 1])
        } else {
            self.at = None;
            Some(&self.draft)
        }
    }
}

/// Where Ctrl+Backspace deletes back to: the start of the word before `caret` (UTF-16 units),
/// spaces before the caret included.
fn word_start(text: &[u16], caret: usize) -> usize {
    let caret = caret.min(text.len());
    let is_space = |u: u16| char::from_u32(u32::from(u)).is_some_and(char::is_whitespace);
    let is_word = |u: u16| char::from_u32(u32::from(u)).is_none_or(char::is_alphanumeric);
    let mut i = caret;
    while i > 0 && is_space(text[i - 1]) {
        i -= 1;
    }
    if i > 0 && is_word(text[i - 1]) {
        while i > 0 && is_word(text[i - 1]) {
            i -= 1;
        }
    } else {
        while i > 0 && !is_space(text[i - 1]) && !is_word(text[i - 1]) {
            i -= 1;
        }
    }
    i
}

const EM_GETSEL: u32 = 0x00B0;
const EM_SETSEL: u32 = 0x00B1;
const EM_REPLACESEL: u32 = 0x00C2;

fn edit_text(hwnd: HWND) -> Vec<u16> {
    let n = unsafe { GetWindowTextLengthW(hwnd) }.max(0) as usize;
    let mut buf = vec![0u16; n + 1];
    let got = unsafe { GetWindowTextW(hwnd, &mut buf) }.max(0) as usize;
    buf.truncate(got);
    buf
}

/// Put `text` in the box with the caret at its end.
fn set_edit_text(hwnd: HWND, text: &str) {
    let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    unsafe {
        let _ = SetWindowTextW(hwnd, PCWSTR(wide.as_ptr()));
        let end = wide.len() - 1;
        let _ = SendMessageW(hwnd, EM_SETSEL, Some(WPARAM(end)), Some(LPARAM(end as isize)));
    }
}

/// Force-focus a topmost popup reliably on Windows 11 even when invoked from a background process.
unsafe fn activate_popup(hwnd: HWND, edit: HWND) {
    unsafe {
        let _ = ShowWindow(hwnd, SW_SHOW);
        let _ = SetWindowPos(
            hwnd,
            Some(HWND_TOPMOST),
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
        );
        let _ = BringWindowToTop(hwnd);
        if !SetForegroundWindow(hwnd).as_bool() {
            let fg = GetForegroundWindow();
            let fg_tid = if fg.0.is_null() {
                0
            } else {
                GetWindowThreadProcessId(fg, None)
            };
            let my_tid = GetCurrentThreadId();
            if fg_tid != 0 && fg_tid != my_tid {
                let _ = AttachThreadInput(fg_tid, my_tid, true);
                let _ = BringWindowToTop(hwnd);
                let _ = SetForegroundWindow(hwnd);
                let _ = AttachThreadInput(fg_tid, my_tid, false);
            }
        }
        let _ = SetFocus(Some(edit));
    }
}

unsafe extern "system" fn edit_subclass_proc(
    hwnd: HWND,
    msg: u32,
    w: WPARAM,
    l: LPARAM,
) -> LRESULT {
    let parent = unsafe { GetParent(hwnd) }.unwrap_or_default();
    let ptr = unsafe { GetWindowLongPtrW(parent, GWLP_USERDATA) } as *const ComposerState;
    if !ptr.is_null() {
        // Shared immutable ref: SetWindowTextW / ShowWindow re-enter WndProc synchronously.
        let st = unsafe { &*ptr };
        if msg == WM_CHAR && (w.0 == 0x0D || w.0 == 0x1B) {
            // Swallow Enter / Esc WM_CHAR so single-line EDIT never triggers MessageBeep.
            return LRESULT(0);
        }
        if msg == WM_CHAR && w.0 == 0x01 {
            // Ctrl+A: select everything (the classic EDIT control beeps instead).
            let _ = unsafe { SendMessageW(hwnd, EM_SETSEL, Some(WPARAM(0)), Some(LPARAM(-1))) };
            return LRESULT(0);
        }
        if msg == WM_CHAR && w.0 == 0x7F {
            // Ctrl+Backspace: delete the word before the caret (the EDIT control types a box).
            let text = edit_text(hwnd);
            let (mut from, mut to) = (0u32, 0u32);
            unsafe {
                let _ = SendMessageW(
                    hwnd,
                    EM_GETSEL,
                    Some(WPARAM(&mut from as *mut u32 as usize)),
                    Some(LPARAM(&mut to as *mut u32 as isize)),
                );
            }
            let start = if from != to { from as usize } else { word_start(&text, to as usize) };
            let empty: [u16; 1] = [0];
            unsafe {
                let _ = SendMessageW(hwnd, EM_SETSEL, Some(WPARAM(start)), Some(LPARAM(to as isize)));
                let _ = SendMessageW(hwnd, EM_REPLACESEL, Some(WPARAM(1)), Some(LPARAM(empty.as_ptr() as isize)));
            }
            return LRESULT(0);
        }
        if msg == WM_KEYDOWN {
            let vk = w.0 as u16;
            if vk == VK_UP.0 || vk == VK_DOWN.0 {
                let current = String::from_utf16_lossy(&edit_text(hwnd));
                let mut h = st.history.borrow_mut();
                let shown = if vk == VK_UP.0 { h.older(&current) } else { h.newer() }.map(str::to_string);
                drop(h);
                if let Some(t) = shown {
                    set_edit_text(hwnd, &t);
                }
                return LRESULT(0);
            }
            if vk == VK_RETURN.0 {
                let text = String::from_utf16_lossy(&edit_text(hwnd)).trim().to_string();
                let empty: [u16; 1] = [0];
                let _ = unsafe { SetWindowTextW(hwnd, PCWSTR(empty.as_ptr())) };
                let _ = unsafe { ShowWindow(parent, SW_HIDE) };
                if !text.is_empty() {
                    st.history.borrow_mut().push(&text);
                    let _ = st.tx.send(text);
                }
                return LRESULT(0);
            }
            if vk == VK_ESCAPE.0 {
                let _ = unsafe { ShowWindow(parent, SW_HIDE) };
                return LRESULT(0);
            }
        }
        let orig: WNDPROC = unsafe { std::mem::transmute(st.orig_edit_proc) };
        return unsafe { CallWindowProcW(orig, hwnd, msg, w, l) };
    }
    unsafe { DefWindowProcW(hwnd, msg, w, l) }
}

unsafe extern "system" fn bar_wnd_proc(hwnd: HWND, msg: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    let ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut ComposerState;
    match msg {
        WM_HOTKEY if w.0 as i32 == HOTKEY_ID => {
            if !ptr.is_null() {
                let st = unsafe { &*ptr };
                if unsafe { IsWindowVisible(hwnd) }.as_bool() {
                    let _ = unsafe { ShowWindow(hwnd, SW_HIDE) };
                } else {
                    let prev = unsafe { GetForegroundWindow() };
                    if !prev.0.is_null() && prev != hwnd {
                        st.last_target
                            .store(prev.0 as isize, std::sync::atomic::Ordering::SeqCst);
                    }
                    st.shown_at.set(Some(Instant::now()));
                    unsafe { activate_popup(hwnd, st.edit) };
                    // What was left in the box is selected: typing replaces it, Right keeps it.
                    let _ = unsafe { SendMessageW(st.edit, EM_SETSEL, Some(WPARAM(0)), Some(LPARAM(-1))) };
                }
            }
            return LRESULT(0);
        }
        WM_SYSCOMMAND if (w.0 & 0xFFF0) == SC_KEYMENU as usize => {
            // Releasing Alt after Ctrl+Alt+Space must not open a system menu or steal focus.
            return LRESULT(0);
        }
        WM_ACTIVATE if (w.0 & 0xFFFF) == 0 => {
            let within_grace = if !ptr.is_null() {
                let st = unsafe { &*ptr };
                st.shown_at
                    .get()
                    .is_some_and(|t| t.elapsed() < Duration::from_millis(180))
            } else {
                false
            };
            if !within_grace {
                let _ = unsafe { ShowWindow(hwnd, SW_HIDE) };
            }
            return LRESULT(0);
        }
        WM_CTLCOLOREDIT | WM_CTLCOLORSTATIC => {
            if !ptr.is_null() {
                let st = unsafe { &*ptr };
                let hdc = HDC(w.0 as *mut _);
                unsafe {
                    SetTextColor(hdc, COLORREF(0x00F9_F5F1));
                    SetBkColor(hdc, COLORREF(0x001A_130F));
                }
                return LRESULT(st.bg_brush.0 as isize);
            }
        }
        WM_ERASEBKGND => {
            if !ptr.is_null() {
                let st = unsafe { &*ptr };
                let hdc = HDC(w.0 as *mut _);
                let mut rc = windows::Win32::Foundation::RECT::default();
                let _ = unsafe { GetClientRect(hwnd, &mut rc) };
                let _ = unsafe { FillRect(hdc, &rc, st.bg_brush) };
                return LRESULT(1);
            }
        }
        WM_APP_CLOSE => {
            let _ = unsafe { DestroyWindow(hwnd) };
            return LRESULT(0);
        }
        WM_DESTROY => {
            unsafe { PostQuitMessage(0) };
            return LRESULT(0);
        }
        _ => {}
    }
    unsafe { DefWindowProcW(hwnd, msg, w, l) }
}

/// What the user has to know about the command bar's key: nothing when it is the usual one.
fn hotkey_line(bound: Option<&str>, usual: &str) -> Option<String> {
    match bound {
        Some(key) if key == usual => None,
        Some(key) => Some(format!("Command bar: {key}")),
        None => Some("Command bar: no free hotkey".into()),
    }
}

pub struct FloatingComposer {
    hwnd_raw: std::sync::Arc<std::sync::atomic::AtomicIsize>,
    last_target: std::sync::Arc<std::sync::atomic::AtomicIsize>,
    shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl FloatingComposer {
    pub fn last_target_hwnd(&self) -> isize {
        self.last_target.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// `tell` gets a line for the user when the usual hotkey is another program's.
    pub fn start(monitor: Rect, dpi_scale_pct: u32, tx: mpsc::Sender<String>, tell: impl Fn(String) + Send + 'static) -> Self {
        let hwnd_raw = std::sync::Arc::new(std::sync::atomic::AtomicIsize::new(0));
        let last_target = std::sync::Arc::new(std::sync::atomic::AtomicIsize::new(0));
        let shutdown = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let h2 = hwnd_raw.clone();
        let lt2 = last_target.clone();
        let s2 = shutdown.clone();
        let scale = (dpi_scale_pct as f32 / 100.0).clamp(1.0, 3.0);

        let thread = std::thread::Builder::new()
            .name("clappy-composer".into())
            .spawn(move || {
                let cls: Vec<u16> = "ClippyClappyComposer\0".encode_utf16().collect();
                let tit: Vec<u16> = "Clippy Clappy Command\0".encode_utf16().collect();
                let edit_cls: Vec<u16> = "EDIT\0".encode_utf16().collect();
                let empty: [u16; 1] = [0];

                unsafe {
                    let inst = GetModuleHandleW(None).unwrap_or_default();
                    let wc = WNDCLASSW {
                        lpfnWndProc: Some(bar_wnd_proc),
                        hInstance: inst.into(),
                        lpszClassName: PCWSTR(cls.as_ptr()),
                        ..Default::default()
                    };
                    let _ = RegisterClassW(&wc);

                    let w = (540.0 * scale).round() as i32;
                    let h = (52.0 * scale).round() as i32;
                    let x = monitor.l + (monitor.w() - w) / 2;
                    let y = monitor.t + (116.0 * scale).round() as i32;

                    let Ok(hwnd) = CreateWindowExW(
                        WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
                        PCWSTR(cls.as_ptr()),
                        PCWSTR(tit.as_ptr()),
                        WS_POPUP | WS_BORDER,
                        x,
                        y,
                        w,
                        h,
                        None,
                        None,
                        Some(inst.into()),
                        None,
                    ) else {
                        return;
                    };
                    let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
                    let dark: i32 = 1;
                    let _ = DwmSetWindowAttribute(
                        hwnd,
                        DWMWA_USE_IMMERSIVE_DARK_MODE,
                        (&dark as *const i32).cast(),
                        size_of::<i32>() as u32,
                    );
                    let round: DWM_WINDOW_CORNER_PREFERENCE = DWMWCP_ROUND;
                    let _ = DwmSetWindowAttribute(
                        hwnd,
                        DWMWA_WINDOW_CORNER_PREFERENCE,
                        (&round as *const DWM_WINDOW_CORNER_PREFERENCE).cast(),
                        size_of::<DWM_WINDOW_CORNER_PREFERENCE>() as u32,
                    );

                    let pad_x = (16.0 * scale).round() as i32;
                    let pad_y = (12.0 * scale).round() as i32;
                    let Ok(edit) = CreateWindowExW(
                        WINDOW_EX_STYLE(0),
                        PCWSTR(edit_cls.as_ptr()),
                        PCWSTR(empty.as_ptr()),
                        WS_CHILD | WS_VISIBLE | WINDOW_STYLE(ES_AUTOHSCROLL as u32),
                        pad_x,
                        pad_y,
                        w - pad_x * 2,
                        h - pad_y * 2,
                        Some(hwnd),
                        Some(HMENU(EDIT_ID as *mut _)),
                        Some(inst.into()),
                        None,
                    ) else {
                        let _ = DestroyWindow(hwnd);
                        return;
                    };

                    let lf = LOGFONTW {
                        lfHeight: -(18.0 * scale).round() as i32,
                        lfWeight: 500,
                        lfQuality: CLEARTYPE_QUALITY,
                        lfFaceName: {
                            let mut arr = [0u16; 32];
                            for (i, c) in "Segoe UI".encode_utf16().take(31).enumerate() {
                                arr[i] = c;
                            }
                            arr
                        },
                        ..Default::default()
                    };
                    let font = CreateFontIndirectW(&lf);
                    let _ = SendMessageW(edit, WM_SETFONT, Some(WPARAM(font.0 as usize)), Some(LPARAM(1)));
                    // EM_SETCUEBANNER = 0x1501 (WPARAM 1 keeps cue visible while empty & focused).
                    let cue: Vec<u16> = "New task\0".encode_utf16().collect();
                    let _ = SendMessageW(
                        edit,
                        0x1501,
                        Some(WPARAM(1)),
                        Some(LPARAM(cue.as_ptr() as isize)),
                    );

                    let bg_brush = CreateSolidBrush(COLORREF(0x001A_130F));
                    let orig_edit_proc = SetWindowLongPtrW(
                        edit,
                        GWLP_WNDPROC,
                        edit_subclass_proc as *const () as usize as isize,
                    );
                    let state = Box::new(ComposerState {
                        edit,
                        bg_brush,
                        tx,
                        orig_edit_proc,
                        shown_at: Cell::new(None),
                        last_target: lt2,
                        history: RefCell::new(History::default()),
                    });
                    let ptr = Box::into_raw(state);
                    SetWindowLongPtrW(hwnd, GWLP_USERDATA, ptr as isize);

                    let candidates: &[(HOT_KEY_MODIFIERS, u32, &str)] = &[
                        (HOT_KEY_MODIFIERS(MOD_CONTROL.0 | MOD_ALT.0), u32::from(VK_SPACE.0), "Ctrl+Alt+Space"),
                        (HOT_KEY_MODIFIERS(MOD_CONTROL.0 | MOD_SHIFT.0), u32::from(VK_SPACE.0), "Ctrl+Shift+Space"),
                        (HOT_KEY_MODIFIERS(MOD_ALT.0 | MOD_SHIFT.0), u32::from(VK_SPACE.0), "Alt+Shift+Space"),
                        (HOT_KEY_MODIFIERS(MOD_CONTROL.0 | MOD_ALT.0), u32::from(VK_K.0), "Ctrl+Alt+K"),
                    ];
                    let mut bound = None;
                    for &(mods, vk, label) in candidates {
                        if RegisterHotKey(Some(hwnd), HOTKEY_ID, mods, vk).is_ok() {
                            bound = Some(label);
                            break;
                        }
                    }
                    match bound {
                        Some(label) => eprintln!("[composer] ready ({label})"),
                        None => eprintln!("[composer] all command-bar hotkeys are already registered by other apps"),
                    }
                    if let Some(line) = hotkey_line(bound, candidates[0].2) {
                        tell(line);
                    }
                    h2.store(hwnd.0 as isize, std::sync::atomic::Ordering::SeqCst);
                    if s2.load(std::sync::atomic::Ordering::SeqCst) {
                        let _ = DestroyWindow(hwnd);
                    }

                    let mut msg = MSG::default();
                    while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
                        let _ = TranslateMessage(&msg);
                        DispatchMessageW(&msg);
                    }

                    h2.store(0, std::sync::atomic::Ordering::SeqCst);
                    let _ = UnregisterHotKey(Some(hwnd), HOTKEY_ID);
                    SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                    let boxed = Box::from_raw(ptr);
                    let _ = DeleteObject(boxed.bg_brush.into());
                    let _ = DeleteObject(font.into());
                }
            })
            .ok();

        Self {
            hwnd_raw,
            last_target,
            shutdown,
            thread,
        }
    }
}

impl Drop for FloatingComposer {
    fn drop(&mut self) {
        self.shutdown
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let raw = self.hwnd_raw.load(std::sync::atomic::Ordering::SeqCst);
        if raw != 0 {
            unsafe {
                let _ = PostMessageW(Some(HWND(raw as *mut _)), WM_APP_CLOSE, WPARAM(0), LPARAM(0));
            }
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_that_is_not_the_usual_one_is_told() {
        assert_eq!(hotkey_line(Some("Ctrl+Alt+Space"), "Ctrl+Alt+Space"), None);
        assert_eq!(hotkey_line(Some("Ctrl+Alt+K"), "Ctrl+Alt+Space").as_deref(), Some("Command bar: Ctrl+Alt+K"));
        assert_eq!(hotkey_line(None, "Ctrl+Alt+Space").as_deref(), Some("Command bar: no free hotkey"));
    }

    /// The real bar, driven by its own messages: `cargo test --lib composer_live -- --ignored`
    /// with `CLAPPY_SHOT=<dir>` writes what it looks like. Run it on a hidden desktop: the bar
    /// takes the keyboard while it is shown.
    #[test]
    #[ignore]
    fn composer_live() {
        use windows::Win32::Storage::Xps::{PRINT_WINDOW_FLAGS, PrintWindow};
        let _ = unsafe {
            windows::Win32::System::Com::CoInitializeEx(None, windows::Win32::System::Com::COINIT_MULTITHREADED)
        };
        let (tx, rx) = mpsc::channel();
        let bar = FloatingComposer::start(Rect::new(0, 0, 1280, 720), 100, tx, |_| {});
        let t0 = Instant::now();
        while bar.hwnd_raw.load(std::sync::atomic::Ordering::SeqCst) == 0 {
            assert!(t0.elapsed() < Duration::from_secs(3), "no window");
            std::thread::sleep(Duration::from_millis(10));
        }
        let hwnd = HWND(bar.hwnd_raw.load(std::sync::atomic::Ordering::SeqCst) as *mut _);
        let cls: Vec<u16> = "EDIT\0".encode_utf16().collect();
        let edit = unsafe { FindWindowExW(Some(hwnd), None, PCWSTR(cls.as_ptr()), PCWSTR::null()) }.unwrap();
        let send = |h: HWND, m: u32, w: usize| unsafe {
            SendMessageW(h, m, Some(WPARAM(w)), Some(LPARAM(0)));
        };
        let typed = |text: &str| text.encode_utf16().for_each(|u| send(edit, WM_CHAR, u as usize));
        let text = || String::from_utf16_lossy(&edit_text(edit));
        let shot = |name: &str| {
            let Ok(dir) = std::env::var("CLAPPY_SHOT") else { return };
            let mut rc = windows::Win32::Foundation::RECT::default();
            unsafe { GetWindowRect(hwnd, &mut rc) }.unwrap();
            let (w, h) = (rc.right - rc.left, rc.bottom - rc.top);
            let mut img = crate::capture::Image::new(w as u32, h as u32);
            unsafe {
                let screen = GetDC(None);
                let dc = CreateCompatibleDC(Some(screen));
                let bmp = CreateCompatibleBitmap(screen, w, h);
                let old = SelectObject(dc, bmp.into());
                let _ = PrintWindow(hwnd, dc, PRINT_WINDOW_FLAGS(0));
                let mut bmi = BITMAPINFO {
                    bmiHeader: BITMAPINFOHEADER {
                        biSize: size_of::<BITMAPINFOHEADER>() as u32,
                        biWidth: w,
                        biHeight: -h,
                        biPlanes: 1,
                        biBitCount: 32,
                        biCompression: BI_RGB.0,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                GetDIBits(dc, bmp, 0, h as u32, Some(img.px.as_mut_ptr().cast()), &mut bmi, DIB_RGB_COLORS);
                img.px.chunks_mut(4).for_each(|p| p[3] = 255);
                SelectObject(dc, old);
                let _ = DeleteObject(bmp.into());
                let _ = DeleteDC(dc);
                ReleaseDC(None, screen);
            }
            let png = crate::capture::WicEncoder::new().unwrap().encode_png(&img).unwrap();
            std::fs::write(std::path::Path::new(&dir).join(name), png).unwrap();
        };

        send(hwnd, WM_HOTKEY, HOTKEY_ID as usize);
        std::thread::sleep(Duration::from_millis(150));
        shot("composer-empty.png");
        typed("open notepad");
        send(edit, WM_KEYDOWN, VK_RETURN.0 as usize);
        assert_eq!(rx.recv_timeout(Duration::from_secs(1)).unwrap(), "open notepad");
        send(hwnd, WM_HOTKEY, HOTKEY_ID as usize);
        typed("type hi");
        send(edit, WM_KEYDOWN, VK_UP.0 as usize);
        assert_eq!(text(), "open notepad");
        send(edit, WM_CHAR, 0x7F);
        assert_eq!(text(), "open ");
        send(edit, WM_KEYDOWN, VK_DOWN.0 as usize);
        assert_eq!(text(), "type hi");
        shot("composer-typed.png");
        send(edit, WM_CHAR, 0x01);
        send(edit, WM_CHAR, 'x' as usize);
        assert_eq!(text(), "x", "Ctrl+A then a letter replaces everything");
    }

    #[test]
    fn up_and_down_walk_the_sent_commands_and_back_to_the_draft() {
        let mut h = History::default();
        assert_eq!(h.older("x"), None);
        h.push("open notepad");
        h.push("type hello");
        h.push("open notepad");
        assert_eq!(h.sent, ["type hello", "open notepad"], "a repeat moves to the end, once");
        assert_eq!(h.older("half writ"), Some("open notepad"));
        assert_eq!(h.older(""), Some("type hello"));
        assert_eq!(h.older(""), None);
        assert_eq!(h.newer(), Some("open notepad"));
        assert_eq!(h.newer(), Some("half writ"));
        assert_eq!(h.newer(), None);
    }

    #[test]
    fn ctrl_backspace_takes_the_word_before_the_caret() {
        let w = |s: &str, caret: usize| -> String {
            let u: Vec<u16> = s.encode_utf16().collect();
            String::from_utf16_lossy(&u[..word_start(&u, caret)])
        };
        assert_eq!(w("open note", 9), "open ");
        assert_eq!(w("open note  ", 11), "open ");
        assert_eq!(w("go to github.com", 16), "go to github.");
        assert_eq!(w("go to github.", 13), "go to github");
        assert_eq!(w("hello", 0), "");
        assert_eq!(w("héllo wörld", 11), "héllo ");
    }
}

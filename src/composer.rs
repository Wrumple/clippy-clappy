//! Pure-Win32 global-hotkey floating command bar (`Ctrl+Alt+Space`):
//! - Zero Electron / zero WebView2 (<3 ms pop-up, ~0 MB extra RAM)
//! - Excluded from screen capture (`WDA_EXCLUDEFROMCAPTURE`) so the vision model never sees it
//! - Rounded dark Windows 11 native frame (`DWMWA_WINDOW_CORNER_PREFERENCE` + `DWMWA_USE_IMMERSIVE_DARK_MODE`)
//! - Press Enter to send a task or live steering update mid-run; Esc hides immediately.

use crate::capture::Rect;
use std::cell::Cell;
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
    HOT_KEY_MODIFIERS, MOD_ALT, MOD_CONTROL, RegisterHotKey, SetFocus, UnregisterHotKey, VK_ESCAPE,
    VK_RETURN, VK_SPACE,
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
        if msg == WM_KEYDOWN {
            let vk = w.0 as u16;
            if vk == VK_RETURN.0 {
                let mut buf = [0u16; 512];
                let n = unsafe { GetWindowTextW(hwnd, &mut buf) };
                let text = String::from_utf16_lossy(&buf[..n.max(0) as usize])
                    .trim()
                    .to_string();
                let empty: [u16; 1] = [0];
                let _ = unsafe { SetWindowTextW(hwnd, PCWSTR(empty.as_ptr())) };
                let _ = unsafe { ShowWindow(parent, SW_HIDE) };
                if !text.is_empty() {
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

    pub fn start(monitor: Rect, dpi_scale_pct: u32, tx: mpsc::Sender<String>) -> Self {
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
                    });
                    let ptr = Box::into_raw(state);
                    SetWindowLongPtrW(hwnd, GWLP_USERDATA, ptr as isize);

                    if RegisterHotKey(
                        Some(hwnd),
                        HOTKEY_ID,
                        HOT_KEY_MODIFIERS(MOD_CONTROL.0 | MOD_ALT.0),
                        u32::from(VK_SPACE.0),
                    )
                    .is_err()
                    {
                        eprintln!("[composer] Ctrl+Alt+Space hotkey already registered by another app");
                    } else {
                        eprintln!("[composer] ready (Ctrl+Alt+Space)");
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

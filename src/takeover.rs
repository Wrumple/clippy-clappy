//! Zero-hook human takeover & double-Esc kill switch using Windows Raw Input (`RIDEV_INPUTSINK`).
//!
//! Raw Input is asynchronous (never blocks mouse/keyboard delivery, never lags games) and sets
//! `RAWINPUTHEADER.hDevice != 0` for real physical hardware while `SendInput` produces `0`.

use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const MOUSE_TAKEOVER_PX: i32 = 14;
pub const DOUBLE_ESC_WINDOW: Duration = Duration::from_secs(1);

#[derive(Debug, Default)]
pub struct TakeoverState {
    pub paused: bool,
    pub killed: bool,
    pub reason: Option<String>,
    pub mouse_accum: i32,
    pub last_mouse_at: Option<Instant>,
    pub last_abs_mouse: Option<(i32, i32)>,
    pub last_esc_at: Option<Instant>,
    pub esc_held: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TakeoverEvent {
    None,
    Paused(String),
    Killed(String),
}

impl TakeoverState {
    pub fn on_real_mouse_move(&mut self, dx: i32, dy: i32, now: Instant) -> TakeoverEvent {
        if self.killed {
            return TakeoverEvent::None;
        }
        if self
            .last_mouse_at
            .is_some_and(|t| now.saturating_duration_since(t) > Duration::from_millis(300))
        {
            self.mouse_accum = 0;
        }
        self.last_mouse_at = Some(now);
        self.mouse_accum = self
            .mouse_accum
            .saturating_add(dx.saturating_abs())
            .saturating_add(dy.saturating_abs());
        if !self.paused && self.mouse_accum >= MOUSE_TAKEOVER_PX {
            self.paused = true;
            let r = "mouse moved".to_string();
            self.reason = Some(r.clone());
            return TakeoverEvent::Paused(r);
        }
        TakeoverEvent::None
    }

    pub fn on_real_mouse_button(&mut self) -> TakeoverEvent {
        if self.killed || self.paused {
            return TakeoverEvent::None;
        }
        self.paused = true;
        let r = "mouse clicked".to_string();
        self.reason = Some(r.clone());
        TakeoverEvent::Paused(r)
    }

    pub fn on_real_abs_mouse_move(&mut self, ax: i32, ay: i32, now: Instant) -> TakeoverEvent {
        let (px, py) = *self.last_abs_mouse.get_or_insert((ax, ay));
        // Absolute Raw Input coordinates span 0..65535; scale roughly to screen pixels (~1/32).
        let dx = (ax - px) / 32;
        let dy = (ay - py) / 32;
        // A slow hand moves less than a pixel at a time: what was not counted is kept.
        self.last_abs_mouse = Some((px + dx * 32, py + dy * 32));
        self.on_real_mouse_move(dx, dy, now)
    }

    pub fn on_real_key_up(&mut self, vk: u16) {
        if vk == 0x1B {
            self.esc_held = false;
        }
    }

    pub fn on_real_key_down(&mut self, vk: u16, now: Instant) -> TakeoverEvent {
        const VK_ESCAPE: u16 = 0x1B;
        if self.killed {
            return TakeoverEvent::None;
        }
        if vk == VK_ESCAPE {
            // Ignore OS key auto-repeat while Esc is still physically held down.
            if self.esc_held {
                return TakeoverEvent::None;
            }
            self.esc_held = true;
            if let Some(prev) = self.last_esc_at
                && now.saturating_duration_since(prev) <= DOUBLE_ESC_WINDOW
            {
                self.killed = true;
                self.paused = true;
                let r = "double-Esc pressed".to_string();
                self.reason = Some(r.clone());
                return TakeoverEvent::Killed(r);
            }
            self.last_esc_at = Some(now);
            if !self.paused {
                self.paused = true;
                let r = "Esc pressed".to_string();
                self.reason = Some(r.clone());
                return TakeoverEvent::Paused(r);
            }
            return TakeoverEvent::None;
        }
        if !self.paused {
            self.paused = true;
            let r = "key pressed".to_string();
            self.reason = Some(r.clone());
            return TakeoverEvent::Paused(r);
        }
        TakeoverEvent::None
    }

    /// Esc while nothing is armed: twice ends the task that is thinking. With no task there is
    /// nothing to end, and Esc belongs to whatever program the user is in.
    pub fn on_esc_unarmed(&mut self, busy: bool, now: Instant) -> TakeoverEvent {
        if self.killed || self.esc_held {
            return TakeoverEvent::None;
        }
        self.esc_held = true;
        if !busy {
            self.last_esc_at = None;
            return TakeoverEvent::None;
        }
        if self.last_esc_at.is_some_and(|prev| now.saturating_duration_since(prev) <= DOUBLE_ESC_WINDOW) {
            self.kill("double-Esc pressed");
            return TakeoverEvent::Killed("double-Esc pressed".into());
        }
        self.last_esc_at = Some(now);
        TakeoverEvent::None
    }

    /// A new task starts with what ended the last one forgotten.
    pub fn begin(&mut self) {
        self.killed = false;
        self.last_esc_at = None;
        self.resume();
    }

    pub fn resume(&mut self) {
        if !self.killed {
            self.paused = false;
            self.reason = None;
            self.mouse_accum = 0;
        }
    }

    pub fn pause(&mut self, why: impl Into<String>) {
        if !self.killed {
            self.paused = true;
            self.reason = Some(why.into());
        }
    }

    pub fn kill(&mut self, why: impl Into<String>) {
        self.killed = true;
        self.paused = true;
        self.reason = Some(why.into());
    }
}

type EventCallback = Box<dyn Fn(TakeoverEvent) + Send + Sync>;

struct Shared {
    paused: AtomicBool,
    killed: AtomicBool,
    armed: AtomicBool,
    /// A moved mouse is a takeover. Not while the task leaves the pointer alone.
    moves: AtomicBool,
    /// A task runs, thinking or acting.
    busy: AtomicBool,
    /// The user asked the program itself to end, not only the task.
    quit: AtomicBool,
    state: Mutex<TakeoverState>,
    on_event: Mutex<Option<EventCallback>>,
}

impl Shared {
    fn new() -> Self {
        Self {
            paused: AtomicBool::new(false),
            killed: AtomicBool::new(false),
            armed: AtomicBool::new(false),
            moves: AtomicBool::new(true),
            busy: AtomicBool::new(false),
            quit: AtomicBool::new(false),
            state: Mutex::new(TakeoverState::default()),
            on_event: Mutex::new(None),
        }
    }

    fn sync_flags(&self, st: &TakeoverState) {
        self.paused.store(st.paused, Ordering::Release);
        self.killed.store(st.killed, Ordering::Release);
    }

    fn emit(&self, ev: TakeoverEvent) {
        if ev == TakeoverEvent::None {
            return;
        }
        if let Ok(cb) = self.on_event.lock()
            && let Some(f) = cb.as_ref()
        {
            f(ev);
        }
    }
}

#[derive(Clone)]
pub struct TakeoverHandle {
    shared: Arc<Shared>,
}

impl TakeoverHandle {
    pub fn is_paused(&self) -> bool {
        self.shared.paused.load(Ordering::Acquire)
    }

    pub fn is_killed(&self) -> bool {
        self.shared.killed.load(Ordering::Acquire)
    }

    pub fn reason(&self) -> Option<String> {
        self.shared
            .state
            .lock()
            .ok()
            .and_then(|s| s.reason.clone())
    }

    pub fn set_armed(&self, armed: bool) {
        if armed
            && let Ok(mut s) = self.shared.state.lock()
        {
            s.mouse_accum = 0;
        }
        self.shared.moves.store(true, Ordering::Release);
        self.shared.armed.store(armed, Ordering::Release);
    }

    /// Armed for a click or a key, while the pointer is the user's to move: for steps that go
    /// through the window's controls.
    pub fn arm_hands_off(&self) {
        self.set_armed(true);
        self.shared.moves.store(false, Ordering::Release);
    }

    pub fn resume(&self) {
        if let Ok(mut s) = self.shared.state.lock() {
            s.resume();
            self.shared.sync_flags(&s);
        }
    }

    pub fn pause(&self, why: impl Into<String>) {
        if let Ok(mut s) = self.shared.state.lock() {
            s.pause(why);
            self.shared.sync_flags(&s);
        }
    }

    pub fn kill(&self, why: impl Into<String>) {
        let ev = {
            let Ok(mut s) = self.shared.state.lock() else {
                self.shared.killed.store(true, Ordering::Release);
                return;
            };
            let msg = why.into();
            s.kill(msg.clone());
            self.shared.sync_flags(&s);
            TakeoverEvent::Killed(msg)
        };
        self.shared.emit(ev);
    }

    /// Held while a task runs: a double Esc ends that task, and the next one starts afresh.
    pub fn task(&self) -> TaskGuard {
        if !self.wants_quit()
            && let Ok(mut s) = self.shared.state.lock()
        {
            s.begin();
            self.shared.sync_flags(&s);
        }
        self.shared.busy.store(true, Ordering::Release);
        TaskGuard(self.shared.clone())
    }

    /// End the task and then the program ("quit" typed while a task runs).
    pub fn quit(&self) {
        self.shared.quit.store(true, Ordering::Release);
        self.kill("user quit");
    }

    pub fn wants_quit(&self) -> bool {
        self.shared.quit.load(Ordering::Acquire)
    }

    pub fn set_callback(&self, f: impl Fn(TakeoverEvent) + Send + Sync + 'static) {
        if let Ok(mut cb) = self.shared.on_event.lock() {
            *cb = Some(Box::new(f));
        }
    }
}

pub struct TaskGuard(Arc<Shared>);

impl Drop for TaskGuard {
    fn drop(&mut self) {
        self.0.busy.store(false, Ordering::Release);
    }
}

pub struct TakeoverWatch {
    handle: TakeoverHandle,
    hwnd: Arc<AtomicIsize>,
    thread: Option<JoinHandle<()>>,
}

impl TakeoverWatch {
    pub fn start() -> Result<Self, String> {
        let shared = Arc::new(Shared::new());
        let hwnd_slot = Arc::new(AtomicIsize::new(0));
        let (tx, rx) = std::sync::mpsc::channel::<Result<(), String>>();
        let s2 = shared.clone();
        let h2 = hwnd_slot.clone();
        let thread = std::thread::Builder::new()
            .name("clappy-takeover".into())
            .spawn(move || run_raw_input_loop(s2, h2, tx))
            .map_err(|e| format!("takeover thread: {e}"))?;
        rx.recv()
            .map_err(|_| "takeover thread stopped before init".to_string())??;
        Ok(Self {
            handle: TakeoverHandle { shared },
            hwnd: hwnd_slot,
            thread: Some(thread),
        })
    }

    pub fn mock() -> Self {
        Self {
            handle: TakeoverHandle {
                shared: Arc::new(Shared::new()),
            },
            hwnd: Arc::new(AtomicIsize::new(0)),
            thread: None,
        }
    }

    pub fn handle(&self) -> TakeoverHandle {
        self.handle.clone()
    }
}

impl Drop for TakeoverWatch {
    fn drop(&mut self) {
        let raw = self.hwnd.load(Ordering::Acquire);
        if raw != 0 {
            use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
            use windows::Win32::UI::WindowsAndMessaging::{PostMessageW, WM_CLOSE};
            unsafe {
                let _ = PostMessageW(Some(HWND(raw as *mut _)), WM_CLOSE, WPARAM(0), LPARAM(0));
            }
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn run_raw_input_loop(
    shared: Arc<Shared>,
    hwnd_slot: Arc<AtomicIsize>,
    ready: std::sync::mpsc::Sender<Result<(), String>>,
) {
    use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::Input::{
        GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER, RID_INPUT,
        RIDEV_INPUTSINK, RIDEV_REMOVE, RIM_TYPEKEYBOARD, RIM_TYPEMOUSE, RegisterRawInputDevices,
    };
    use windows::Win32::UI::WindowsAndMessaging::*;
    use windows::core::PCWSTR;

    thread_local! {
        static CTX: std::cell::RefCell<Option<Arc<Shared>>> = const { std::cell::RefCell::new(None) };
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        if msg == WM_INPUT {
            let mut size = 0u32;
            let hri = HRAWINPUT(lp.0 as *mut _);
            let hdr_sz = size_of::<RAWINPUTHEADER>() as u32;
            let r = unsafe { GetRawInputData(hri, RID_INPUT, None, &mut size, hdr_sz) };
            if r == 0 && size > 0 && size <= 512 {
                let mut buf = [0u64; 64];
                let got = unsafe {
                    GetRawInputData(hri, RID_INPUT, Some(buf.as_mut_ptr().cast()), &mut size, hdr_sz)
                };
                if got != u32::MAX && got as usize >= size_of::<RAWINPUTHEADER>() {
                    let ri = unsafe { &*(buf.as_ptr() as *const RAWINPUT) };
                    if !ri.header.hDevice.is_invalid() {
                        CTX.with(|c| {
                            if let Some(shared) = c.borrow().as_ref() {
                                handle_hardware_input(shared, ri);
                            }
                        });
                    }
                }
            }
            return LRESULT(0);
        }
        if msg == WM_CLOSE {
            unsafe {
                let _ = DestroyWindow(hwnd);
            }
            return LRESULT(0);
        }
        if msg == WM_DESTROY {
            unsafe { PostQuitMessage(0) };
            return LRESULT(0);
        }
        unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
    }

    fn handle_hardware_input(shared: &Shared, ri: &RAWINPUT) {
        const RI_KEY_BREAK: u16 = 1;
        const VK_ESCAPE: u16 = 0x1B;
        const MOUSE_MOVE_ABSOLUTE_FLAG: u16 = 0x0001;
        const BUTTON_DOWN_MASK: u16 = 0x0001 | 0x0004 | 0x0010;
        let now = Instant::now();
        let armed = shared.armed.load(Ordering::Acquire);
        let ev = {
            let Ok(mut st) = shared.state.lock() else {
                return;
            };
            let ev = if ri.header.dwType == RIM_TYPEMOUSE.0 {
                if !armed {
                    st.last_abs_mouse = None;
                    TakeoverEvent::None
                } else {
                    let m = unsafe { &ri.data.mouse };
                    let btn = unsafe { m.Anonymous.Anonymous.usButtonFlags };
                    if (btn & BUTTON_DOWN_MASK) != 0 {
                        st.on_real_mouse_button()
                    } else if !shared.moves.load(Ordering::Acquire) {
                        TakeoverEvent::None
                    } else if (m.usFlags.0 & MOUSE_MOVE_ABSOLUTE_FLAG) != 0 {
                        st.on_real_abs_mouse_move(m.lLastX, m.lLastY, now)
                    } else if m.lLastX != 0 || m.lLastY != 0 {
                        st.on_real_mouse_move(m.lLastX, m.lLastY, now)
                    } else {
                        TakeoverEvent::None
                    }
                }
            } else if ri.header.dwType == RIM_TYPEKEYBOARD.0 {
                let kb = unsafe { &ri.data.keyboard };
                let is_up = (kb.Flags & RI_KEY_BREAK) != 0;
                if is_up {
                    st.on_real_key_up(kb.VKey);
                    TakeoverEvent::None
                } else if kb.VKey == VK_ESCAPE && !armed {
                    st.on_esc_unarmed(shared.busy.load(Ordering::Acquire), now)
                } else if armed {
                    st.on_real_key_down(kb.VKey, now)
                } else {
                    TakeoverEvent::None
                }
            } else {
                TakeoverEvent::None
            };
            shared.sync_flags(&st);
            ev
        };
        shared.emit(ev);
    }

    CTX.with(|c| *c.borrow_mut() = Some(shared));
    let class_name: Vec<u16> = "ClippyClappyTakeover\0".encode_utf16().collect();
    unsafe {
        let inst = GetModuleHandleW(None).unwrap_or_default();
        let wc = WNDCLASSW {
            lpfnWndProc: Some(wnd_proc),
            hInstance: inst.into(),
            lpszClassName: PCWSTR(class_name.as_ptr()),
            ..Default::default()
        };
        let _ = RegisterClassW(&wc);
        let Ok(hwnd) = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            PCWSTR(class_name.as_ptr()),
            PCWSTR::null(),
            WINDOW_STYLE(0),
            0,
            0,
            0,
            0,
            Some(HWND_MESSAGE),
            None,
            Some(inst.into()),
            None,
        ) else {
            let _ = ready.send(Err("CreateWindowExW for Raw Input failed".into()));
            return;
        };
        hwnd_slot.store(hwnd.0 as isize, Ordering::Release);

        let devices = [
            RAWINPUTDEVICE {
                usUsagePage: 0x01,
                usUsage: 0x02,
                dwFlags: RIDEV_INPUTSINK,
                hwndTarget: hwnd,
            },
            RAWINPUTDEVICE {
                usUsagePage: 0x01,
                usUsage: 0x06,
                dwFlags: RIDEV_INPUTSINK,
                hwndTarget: hwnd,
            },
        ];
        if let Err(e) = RegisterRawInputDevices(&devices, size_of::<RAWINPUTDEVICE>() as u32) {
            let _ = DestroyWindow(hwnd);
            let _ = ready.send(Err(format!("RegisterRawInputDevices: {}", e.message())));
            return;
        }
        let _ = ready.send(Ok(()));

        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        let remove = [
            RAWINPUTDEVICE {
                usUsagePage: 0x01,
                usUsage: 0x02,
                dwFlags: RIDEV_REMOVE,
                hwndTarget: HWND::default(),
            },
            RAWINPUTDEVICE {
                usUsagePage: 0x01,
                usUsage: 0x06,
                dwFlags: RIDEV_REMOVE,
                hwndTarget: HWND::default(),
            },
        ];
        let _ = RegisterRawInputDevices(&remove, size_of::<RAWINPUTDEVICE>() as u32);
        hwnd_slot.store(0, Ordering::Release);
    }
    CTX.with(|c| *c.borrow_mut() = None);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn esc_twice_in_another_program_is_not_for_clippy() {
        let (mut s, t) = (TakeoverState::default(), Instant::now());
        let press = |s: &mut TakeoverState, busy, ms| {
            let ev = s.on_esc_unarmed(busy, t + Duration::from_millis(ms));
            s.on_real_key_up(0x1B);
            ev
        };
        assert_eq!((press(&mut s, false, 0), press(&mut s, false, 150)), (TakeoverEvent::None, TakeoverEvent::None));
        assert!(!s.killed, "nothing ran");
        assert_eq!(press(&mut s, true, 300), TakeoverEvent::None, "one from before the task does not count");
        assert!(matches!(press(&mut s, true, 450), TakeoverEvent::Killed(_)));
        let watch = TakeoverWatch::mock();
        let h = watch.handle();
        h.kill("double-Esc pressed");
        assert!(h.is_killed() && !h.wants_quit(), "the task ends, the program goes on");
        let task = h.task();
        assert!(!h.is_killed() && !h.is_paused(), "the next task starts afresh");
        h.quit();
        drop(task);
        assert!(h.wants_quit() && h.is_killed());
    }

    #[test]
    fn a_slow_hand_on_a_remote_desktop_pauses_too() {
        let (mut s, t) = (TakeoverState::default(), Instant::now());
        for i in 0..200 {
            s.on_real_abs_mouse_move(32_000 + i * 20, 32_000, t + Duration::from_millis(8 * i as u64));
        }
        assert!(s.paused, "125 pixels in 1.6 s");
    }

    #[test]
    fn mouse_takeover_and_double_esc_work() {
        let mut s = TakeoverState::default();
        let t0 = Instant::now();
        assert_eq!(s.on_real_mouse_move(3, 2, t0), TakeoverEvent::None);
        assert!(matches!(
            s.on_real_mouse_move(12, 0, t0 + Duration::from_millis(40)),
            TakeoverEvent::Paused(_)
        ));
        s.resume();
        assert!(!s.paused);
        let _ = s.on_real_key_down(0x1B, t0 + Duration::from_millis(100));
        // Auto-repeat while still held must NOT kill.
        assert_eq!(
            s.on_real_key_down(0x1B, t0 + Duration::from_millis(200)),
            TakeoverEvent::None
        );
        assert!(!s.killed);
        s.on_real_key_up(0x1B);
        assert!(matches!(
            s.on_real_key_down(0x1B, t0 + Duration::from_millis(300)),
            TakeoverEvent::Killed(_)
        ));

        // Absolute mouse first sample must not trigger false pause.
        let mut s2 = TakeoverState::default();
        assert_eq!(
            s2.on_real_abs_mouse_move(32000, 32000, t0),
            TakeoverEvent::None
        );
        assert!(!s2.paused);
        s.resume();
        assert!(s.killed);
    }
}

//! Ultra-fast persistent Windows.Graphics.Capture monitor stream:
//! - Keeps ONE D3D11 device, WGC frame pool, staging texture, and IWICImagingFactory alive
//! - Zero-copy <0.5 ms idle short-circuit when DWM hasn't repainted
//! - Pure-Rust 2x2 area downscaler directly on BGRA pixels (~2-4 ms on 2880x1800)
//! - Masks every private window via `PrivacyGuard` BEFORE downscaling or encoding.

use crate::privacy::PrivacyGuard;
use std::time::{Duration, Instant};
use windows::Graphics::Capture::{
    Direct3D11CaptureFramePool, GraphicsCaptureItem, GraphicsCaptureSession,
};
use windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
use windows::Graphics::DirectX::DirectXPixelFormat;
use windows::Win32::Foundation::{HMODULE, HWND, LPARAM, RECT};
use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_HARDWARE;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAP_READ,
    D3D11_MAPPED_SUBRESOURCE, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::IDXGIDevice;
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::Graphics::Imaging::*;
use windows::Win32::Storage::Xps::{PRINT_WINDOW_FLAGS, PrintWindow};
use windows::Win32::System::Com::StructuredStorage::{
    CreateStreamOnHGlobal, GetHGlobalFromStream, IPropertyBag2, PROPBAG2,
};
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize,
    IStream, STATFLAG_NONAME, STATSTG,
};
use windows::Win32::System::Memory::{GlobalLock, GlobalSize, GlobalUnlock};
use windows::Win32::System::Variant::VARIANT;
use windows::Win32::System::WinRT::Direct3D11::{
    CreateDirect3D11DeviceFromDXGIDevice, IDirect3DDxgiInterfaceAccess,
};
use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetDpiForMonitor, MDT_EFFECTIVE_DPI,
    SetProcessDpiAwarenessContext,
};
use windows::Win32::UI::Shell::{
    QUNS_BUSY, QUNS_RUNNING_D3D_FULL_SCREEN, SHQueryUserNotificationState,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetWindowRect, SPI_GETSCREENSAVERRUNNING, SystemParametersInfoW,
};
use windows::core::{BOOL, GUID, Interface, PWSTR};

const THUMB_W: usize = 64;
const THUMB_H: usize = 36;
const THUMB_LEN: usize = THUMB_W * THUMB_H * 3;

/// One-time process setup: Per-Monitor DPI v2 + COM MTA.
pub fn process_setup() {
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
    }
}

/// RAII COM MTA guard for worker threads that call UIA or WinRT OCR.
pub struct ComMtaGuard(bool);

impl ComMtaGuard {
    pub fn enter() -> Self {
        let ok = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED).is_ok() };
        Self(ok)
    }
}

impl Drop for ComMtaGuard {
    fn drop(&mut self) {
        if self.0 {
            unsafe {
                CoUninitialize();
            }
        }
    }
}

/// Screen or pixel rectangle `[l, r) x [t, b)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Rect {
    pub l: i32,
    pub t: i32,
    pub r: i32,
    pub b: i32,
}

impl Rect {
    pub fn new(l: i32, t: i32, r: i32, b: i32) -> Self {
        Self { l, t, r, b }
    }
    pub fn w(&self) -> i32 {
        (self.r - self.l).max(0)
    }
    pub fn h(&self) -> i32 {
        (self.b - self.t).max(0)
    }
    pub fn empty(&self) -> bool {
        self.r <= self.l || self.b <= self.t
    }
    pub fn contains(&self, x: i32, y: i32) -> bool {
        x >= self.l && x < self.r && y >= self.t && y < self.b
    }
    pub fn intersect(&self, o: &Rect) -> Rect {
        Rect::new(
            self.l.max(o.l),
            self.t.max(o.t),
            self.r.min(o.r),
            self.b.min(o.b),
        )
    }
}

/// Top-down 32-bit BGRA image buffer.
#[derive(Clone)]
pub struct Image {
    pub w: u32,
    pub h: u32,
    pub px: Vec<u8>,
}

impl Image {
    pub fn new(w: u32, h: u32) -> Self {
        Self {
            w,
            h,
            px: vec![0; (w as usize) * (h as usize) * 4],
        }
    }

    pub fn fill(&mut self, r: Rect, bgr: [u8; 3]) {
        let r = r.intersect(&Rect::new(0, 0, self.w as i32, self.h as i32));
        if r.empty() {
            return;
        }
        for y in r.t..r.b {
            let row = (y as usize) * (self.w as usize) * 4;
            for x in r.l..r.r {
                let i = row + (x as usize) * 4;
                self.px[i] = bgr[0];
                self.px[i + 1] = bgr[1];
                self.px[i + 2] = bgr[2];
                self.px[i + 3] = 255;
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Monitor {
    pub index: usize,
    pub rect: Rect,
    pub primary: bool,
    pub scale: u32,
    pub hmon: isize,
}

pub fn monitors() -> Vec<Monitor> {
    let mut hs: Vec<isize> = Vec::new();
    unsafe extern "system" fn visit(m: HMONITOR, _dc: HDC, _r: *mut RECT, lp: LPARAM) -> BOOL {
        let v = unsafe { &mut *(lp.0 as *mut Vec<isize>) };
        v.push(m.0 as isize);
        BOOL(1)
    }
    unsafe {
        let _ = EnumDisplayMonitors(None, None, Some(visit), LPARAM(&mut hs as *mut Vec<isize> as isize));
    }
    let mut out = Vec::new();
    for raw in hs {
        let m = HMONITOR(raw as *mut _);
        let mut mi = MONITORINFOEXW::default();
        mi.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
        if !unsafe { GetMonitorInfoW(m, &mut mi.monitorInfo) }.as_bool() {
            continue;
        }
        let (mut dx, mut dy) = (96u32, 96u32);
        let _ = unsafe { GetDpiForMonitor(m, MDT_EFFECTIVE_DPI, &mut dx, &mut dy) };
        let r = mi.monitorInfo.rcMonitor;
        out.push(Monitor {
            index: 0,
            rect: Rect::new(r.left, r.top, r.right, r.bottom),
            primary: mi.monitorInfo.dwFlags & 1 != 0,
            scale: (dx * 100 / 96).max(100),
            hmon: raw,
        });
    }
    out.sort_by_key(|m| (!m.primary, m.rect.l, m.rect.t));
    for (i, m) in out.iter_mut().enumerate() {
        m.index = i;
    }
    out
}

/// True while a fullscreen game or presentation is in front on the screen the owner sees.
/// Windows answers for the calling thread's desktop, and a desktop with no shell on it (a hidden
/// one an agent works on) reads as busy whatever is on the screen: off the input desktop the
/// question is put from a thread moved onto it. Where that cannot be done the answer is the one
/// for this desktop, as before.
pub fn is_fullscreen_game() -> bool {
    fn ask() -> bool {
        unsafe {
            matches!(
                SHQueryUserNotificationState(),
                Ok(QUNS_RUNNING_D3D_FULL_SCREEN | QUNS_BUSY)
            )
        }
    }
    if on_input_desktop() {
        return ask();
    }
    std::thread::spawn(|| {
        use windows::Win32::System::StationsAndDesktops::{
            CloseDesktop, DESKTOP_ACCESS_FLAGS, GetThreadDesktop, OpenInputDesktop, SetThreadDesktop,
        };
        use windows::Win32::System::Threading::GetCurrentThreadId;
        unsafe {
            let Ok(own) = GetThreadDesktop(GetCurrentThreadId()) else {
                return ask();
            };
            // DESKTOP_READOBJECTS | DESKTOP_ENUMERATE
            let Ok(input) = OpenInputDesktop(Default::default(), false, DESKTOP_ACCESS_FLAGS(0x0001 | 0x0040)) else {
                return ask();
            };
            let moved = SetThreadDesktop(input).is_ok();
            let busy = ask();
            if moved {
                let _ = SetThreadDesktop(own);
            }
            let _ = CloseDesktop(input);
            busy
        }
    })
    .join()
    .unwrap_or(true)
}

/// Whether the calling thread is on the desktop the owner's input goes to. True when Windows
/// will not say (the lock screen): the caller then asks on its own desktop.
fn on_input_desktop() -> bool {
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::StationsAndDesktops::{
        CloseDesktop, DESKTOP_ACCESS_FLAGS, GetThreadDesktop, GetUserObjectInformationW, HDESK,
        OpenInputDesktop, UOI_NAME,
    };
    use windows::Win32::System::Threading::GetCurrentThreadId;
    unsafe fn name(h: HDESK) -> Option<Vec<u16>> {
        let mut buf = [0u16; 256];
        unsafe {
            GetUserObjectInformationW(
                HANDLE(h.0),
                UOI_NAME,
                Some(buf.as_mut_ptr().cast()),
                (buf.len() * 2) as u32,
                None,
            )
            .ok()?;
        }
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        Some(buf[..len].to_vec())
    }
    unsafe {
        let Ok(own) = GetThreadDesktop(GetCurrentThreadId()) else {
            return true;
        };
        let Ok(input) = OpenInputDesktop(Default::default(), false, DESKTOP_ACCESS_FLAGS(0x0001)) else {
            return true;
        };
        let same = match (name(own), name(input)) {
            (Some(a), Some(b)) => a == b,
            _ => true,
        };
        let _ = CloseDesktop(input);
        same
    }
}

fn system_flag(what: windows::Win32::UI::WindowsAndMessaging::SYSTEM_PARAMETERS_INFO_ACTION) -> bool {
    let mut on = BOOL(0);
    unsafe {
        let _ = SystemParametersInfoW(what, 0, Some((&mut on as *mut BOOL).cast()), Default::default());
    }
    on.as_bool()
}

fn screen_saver_running() -> bool {
    system_flag(SPI_GETSCREENSAVERRUNNING)
}

/// False on the lock screen (Winlogon desktop): nothing typed or clicked arrives there.
fn input_desktop_open() -> bool {
    use windows::Win32::System::StationsAndDesktops::{
        CloseDesktop, DESKTOP_ACCESS_FLAGS, OpenInputDesktop,
    };
    unsafe {
        match OpenInputDesktop(Default::default(), false, DESKTOP_ACCESS_FLAGS(0x0001)) {
            Ok(h) => {
                let _ = CloseDesktop(h);
                true
            }
            Err(_) => false,
        }
    }
}

pub fn is_session_locked() -> bool {
    screen_saver_running() || !input_desktop_open()
}

/// `--no-wake` clears this: a running screen saver then refuses the task as it used to.
pub static WAKE_SCREEN_SAVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Close a running screen saver the way Windows documents it: WM_CLOSE to its window, on its
/// own desktop or (a saver without a password) in front on the normal one.
fn close_screen_saver() {
    use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
    use windows::Win32::System::StationsAndDesktops::{
        CloseDesktop, DESKTOP_CONTROL_FLAGS, EnumDesktopWindows, OpenDesktopW,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        GetClassNameW, GetForegroundWindow, PostMessageW, WM_CLOSE,
    };
    unsafe extern "system" fn close(h: HWND, _: LPARAM) -> BOOL {
        unsafe {
            let _ = PostMessageW(Some(h), WM_CLOSE, WPARAM(0), LPARAM(0));
        }
        BOOL(1)
    }
    unsafe {
        // DESKTOP_READOBJECTS | DESKTOP_WRITEOBJECTS
        if let Ok(desk) = OpenDesktopW(windows::core::w!("Screen-saver"), DESKTOP_CONTROL_FLAGS(0), false, 0x0001 | 0x0080) {
            let _ = EnumDesktopWindows(Some(desk), Some(close), LPARAM(0));
            let _ = CloseDesktop(desk);
        }
        let fg = GetForegroundWindow();
        let mut class = [0u16; 64];
        let n = GetClassNameW(fg, &mut class) as usize;
        if String::from_utf16_lossy(&class[..n]) == "WindowsScreenSaverClass" {
            let _ = PostMessageW(Some(fg), WM_CLOSE, WPARAM(0), LPARAM(0));
        }
    }
}

/// Get the desktop ready for a task. A running screen saver is closed (it hides the screen
/// and would swallow the first click); a locked PC is refused, since no input reaches it.
pub fn ensure_desktop_ready() -> Result<(), String> {
    use std::sync::atomic::Ordering;
    if screen_saver_running() {
        if !WAKE_SCREEN_SAVER.load(Ordering::Relaxed) {
            return Err("screen saver is active".into());
        }
        // A saver that asks for the password on resume only leads to the lock screen.
        if system_flag(windows::Win32::UI::WindowsAndMessaging::SPI_GETSCREENSAVESECURE) {
            return Err("the PC is locked".into());
        }
        let end = std::time::Instant::now() + Duration::from_secs(3);
        while screen_saver_running() {
            close_screen_saver();
            if std::time::Instant::now() >= end {
                return Err("the screen saver did not close".into());
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        // The desktop repaints and the window that was in front takes the keyboard back.
        std::thread::sleep(Duration::from_millis(300));
    }
    if input_desktop_open() { Ok(()) } else { Err("the PC is locked".into()) }
}

pub fn fit(w: u32, h: u32, max_edge: u32) -> (u32, u32) {
    let long = w.max(h);
    if max_edge == 0 || long <= max_edge {
        return (w, h);
    }
    let k = f64::from(max_edge) / f64::from(long);
    (
        ((f64::from(w) * k).round() as u32).max(1),
        ((f64::from(h) * k).round() as u32).max(1),
    )
}

pub fn thumbnail(img: &Image) -> [u8; THUMB_LEN] {
    let mut out = [0u8; THUMB_LEN];
    if img.w == 0 || img.h == 0 || img.px.len() < (img.w as usize) * (img.h as usize) * 4 {
        return out;
    }
    let (w, h) = (img.w as usize, img.h as usize);
    for ty in 0..THUMB_H {
        let sy = (ty * h) / THUMB_H;
        let row = sy * w * 4;
        for tx in 0..THUMB_W {
            let sx = (tx * w) / THUMB_W;
            let src = row + sx * 4;
            let dst = (ty * THUMB_W + tx) * 3;
            out[dst] = img.px[src];
            out[dst + 1] = img.px[src + 1];
            out[dst + 2] = img.px[src + 2];
        }
    }
    out
}

pub fn frame_diff(a: &[u8; THUMB_LEN], b: &[u8; THUMB_LEN]) -> f32 {
    let mut sum = 0u64;
    for i in 0..THUMB_LEN {
        sum += u64::from(a[i].abs_diff(b[i]));
    }
    (sum as f64 / (THUMB_LEN as f64 * 255.0)) as f32
}

/// Fast pure-Rust 2x2-supersampled BGRA downscale (~2-4 ms on 2880x1800 -> 1024x640).
pub fn downscale_fast(img: &Image, dw: u32, dh: u32) -> Image {
    if img.w == 0 || img.h == 0 || dw == 0 || dh == 0 {
        return Image::new(dw.max(1), dh.max(1));
    }
    if dw == img.w && dh == img.h {
        return img.clone();
    }
    let (sw, sh) = (img.w as usize, img.h as usize);
    let (dw_u, dh_u) = (dw.max(1) as usize, dh.max(1) as usize);
    let mut out = Image::new(dw.max(1), dh.max(1));
    let x_step = ((sw << 16) / dw_u).max(1);
    let y_step = ((sh << 16) / dh_u).max(1);
    let (x_half, y_half) = (x_step >> 1, y_step >> 1);
    let (max_x, max_y) = (sw.saturating_sub(1), sh.saturating_sub(1));

    for dy in 0..dh_u {
        let fy = dy * y_step;
        let y0 = (fy >> 16).min(max_y);
        let y1 = ((fy + y_half) >> 16).min(max_y);
        let row0 = y0 * sw * 4;
        let row1 = y1 * sw * 4;
        let drow = dy * dw_u * 4;
        for dx in 0..dw_u {
            let fx = dx * x_step;
            let x0 = (fx >> 16).min(max_x) * 4;
            let x1 = ((fx + x_half) >> 16).min(max_x) * 4;
            let (i00, i01, i10, i11) = (row0 + x0, row0 + x1, row1 + x0, row1 + x1);
            let di = drow + dx * 4;
            out.px[di] = ((u16::from(img.px[i00])
                + u16::from(img.px[i01])
                + u16::from(img.px[i10])
                + u16::from(img.px[i11])
                + 2)
                >> 2) as u8;
            out.px[di + 1] = ((u16::from(img.px[i00 + 1])
                + u16::from(img.px[i01 + 1])
                + u16::from(img.px[i10 + 1])
                + u16::from(img.px[i11 + 1])
                + 2)
                >> 2) as u8;
            out.px[di + 2] = ((u16::from(img.px[i00 + 2])
                + u16::from(img.px[i01 + 2])
                + u16::from(img.px[i10 + 2])
                + u16::from(img.px[i11 + 2])
                + 2)
                >> 2) as u8;
            out.px[di + 3] = 255;
        }
    }
    out
}

/// Reusable WIC encoder (cached once per stream, zero per-frame CoCreateInstance overhead).
pub struct WicEncoder {
    factory: IWICImagingFactory,
}

impl WicEncoder {
    pub fn new() -> Result<Self, String> {
        let factory = unsafe { CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER) }
            .map_err(|e| format!("WIC: {}", e.message()))?;
        Ok(Self { factory })
    }

    pub fn encode_jpeg(&self, img: &Image, quality: u8) -> Result<Vec<u8>, String> {
        self.encode(img, GUID_ContainerFormatJpeg, Some(quality))
    }

    pub fn encode_png(&self, img: &Image) -> Result<Vec<u8>, String> {
        self.encode(img, GUID_ContainerFormatPng, None)
    }

    fn encode(&self, img: &Image, container: GUID, jpeg_quality: Option<u8>) -> Result<Vec<u8>, String> {
        unsafe {
            let src = self
                .factory
                .CreateBitmapFromMemory(
                    img.w,
                    img.h,
                    &GUID_WICPixelFormat32bppBGRA,
                    img.w * 4,
                    &img.px,
                )
                .map_err(|e| e.message())?;
            let conv = self
                .factory
                .CreateFormatConverter()
                .map_err(|e| e.message())?;
            conv.Initialize(
                &src,
                &GUID_WICPixelFormat24bppBGR,
                WICBitmapDitherTypeNone,
                None,
                0.0,
                WICBitmapPaletteTypeCustom,
            )
            .map_err(|e| e.message())?;
            let stream: IStream = CreateStreamOnHGlobal(Default::default(), true)
                .map_err(|e| e.message())?;
            let enc = self
                .factory
                .CreateEncoder(&container, std::ptr::null())
                .map_err(|e| e.message())?;
            enc.Initialize(&stream, WICBitmapEncoderNoCache)
                .map_err(|e| e.message())?;
            let mut frame = None;
            let mut props: Option<IPropertyBag2> = None;
            enc.CreateNewFrame(&mut frame, &mut props)
                .map_err(|e| e.message())?;
            let frame = frame.ok_or("WIC frame missing")?;
            if let (Some(q), Some(bag)) = (jpeg_quality, props.as_ref()) {
                let mut name: Vec<u16> = "ImageQuality\0".encode_utf16().collect();
                let pb = PROPBAG2 {
                    pstrName: PWSTR(name.as_mut_ptr()),
                    ..Default::default()
                };
                let val = VARIANT::from(f32::from(q.clamp(30, 95)) / 100.0);
                let _ = bag.Write(1, &pb, &val);
            }
            frame.Initialize(props.as_ref()).map_err(|e| e.message())?;
            frame.SetSize(img.w, img.h).map_err(|e| e.message())?;
            let mut pf = GUID_WICPixelFormat24bppBGR;
            frame.SetPixelFormat(&mut pf).map_err(|e| e.message())?;
            frame
                .WriteSource(&conv, std::ptr::null())
                .map_err(|e| e.message())?;
            frame.Commit().map_err(|e| e.message())?;
            enc.Commit().map_err(|e| e.message())?;
            let hg = GetHGlobalFromStream(&stream).map_err(|e| e.message())?;
            let alloc_sz = GlobalSize(hg);
            let mut stat = STATSTG::default();
            let sz = if stream.Stat(&mut stat, STATFLAG_NONAME).is_ok() {
                (stat.cbSize as usize).min(alloc_sz)
            } else {
                alloc_sz
            };
            let p = GlobalLock(hg) as *const u8;
            if p.is_null() {
                return Err("WIC stream unreadable".into());
            }
            let out = std::slice::from_raw_parts(p, sz).to_vec();
            let _ = GlobalUnlock(hg);
            Ok(out)
        }
    }
}

pub fn grab_screen_gdi(r: Rect) -> Result<Image, String> {
    let (w, h) = (r.w(), r.h());
    if w <= 0 || h <= 0 {
        return Err(format!("empty screen rect {w}x{h}"));
    }
    unsafe {
        let dc = CreateCompatibleDC(None);
        let bmi = BITMAPINFO {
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
        let mut bits = std::ptr::null_mut();
        let bmp = CreateDIBSection(Some(dc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0)
            .map_err(|e| {
                let _ = DeleteDC(dc);
                format!("DIB: {}", e.message())
            })?;
        let old = SelectObject(dc, bmp.into());
        let screen = GetDC(None);
        let res = BitBlt(dc, 0, 0, w, h, Some(screen), r.l, r.t, SRCCOPY | CAPTUREBLT);
        ReleaseDC(None, screen);
        let out = res.map_err(|e| format!("BitBlt: {}", e.message())).map(|()| {
            let _ = GdiFlush();
            let mut px = std::slice::from_raw_parts(bits as *const u8, (w * h * 4) as usize).to_vec();
            for p in px.as_chunks_mut::<4>().0 {
                p[3] = 255;
            }
            Image {
                w: w as u32,
                h: h as u32,
                px,
            }
        });
        SelectObject(dc, old);
        let _ = DeleteObject(bmp.into());
        let _ = DeleteDC(dc);
        out
    }
}

pub fn grab_window_print(h: HWND) -> Result<(Image, Rect), String> {
    let mut wr = RECT::default();
    unsafe { GetWindowRect(h, &mut wr) }.map_err(|e| e.message())?;
    let r = Rect::new(wr.left, wr.top, wr.right, wr.bottom);
    let (w, hh) = (r.w(), r.h());
    if w <= 0 || hh <= 0 {
        return Err("window has no size".into());
    }
    unsafe {
        let dc = CreateCompatibleDC(None);
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -hh,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits = std::ptr::null_mut();
        let bmp = CreateDIBSection(Some(dc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0)
            .map_err(|e| {
                let _ = DeleteDC(dc);
                e.message()
            })?;
        let old = SelectObject(dc, bmp.into());
        let ok = PrintWindow(h, dc, PRINT_WINDOW_FLAGS(2)).as_bool();
        let _ = GdiFlush();
        let img = if ok {
            let mut px = std::slice::from_raw_parts(bits as *const u8, (w * hh * 4) as usize).to_vec();
            for p in px.as_chunks_mut::<4>().0 {
                p[3] = 255;
            }
            Ok((
                Image {
                    w: w as u32,
                    h: hh as u32,
                    px,
                },
                r,
            ))
        } else {
            Err("PrintWindow failed".into())
        };
        SelectObject(dc, old);
        let _ = DeleteObject(bmp.into());
        let _ = DeleteDC(dc);
        img
    }
}

struct PersistentWgc {
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    pool: Direct3D11CaptureFramePool,
    session: GraphicsCaptureSession,
    staging: Option<(u32, u32, ID3D11Texture2D)>,
}

impl PersistentWgc {
    fn open(hmon: HMONITOR, cursor: bool) -> Result<Self, String> {
        unsafe {
            let (mut device, mut context) = (None::<ID3D11Device>, None::<ID3D11DeviceContext>);
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )
            .map_err(|e| format!("D3D11: {}", e.message()))?;
            let (device, context) = (
                device.ok_or("no Direct3D device")?,
                context.ok_or("no Direct3D context")?,
            );
            let dxgi: IDXGIDevice = device.cast().map_err(|e| e.message())?;
            let winrt: IDirect3DDevice = CreateDirect3D11DeviceFromDXGIDevice(&dxgi)
                .and_then(|i| i.cast())
                .map_err(|e| e.message())?;
            let interop = windows::core::factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>()
                .map_err(|e| e.message())?;
            let item: GraphicsCaptureItem = interop
                .CreateForMonitor(hmon)
                .map_err(|e| e.message())?;
            let size = item.Size().map_err(|e| e.message())?;
            if size.Width <= 0 || size.Height <= 0 {
                return Err("monitor has no size".into());
            }
            let pool = Direct3D11CaptureFramePool::CreateFreeThreaded(
                &winrt,
                DirectXPixelFormat::B8G8R8A8UIntNormalized,
                2,
                size,
            )
            .map_err(|e| e.message())?;
            let session = pool.CreateCaptureSession(&item).map_err(|e| e.message())?;
            let _ = session.SetIsBorderRequired(false);
            let _ = session.SetIsCursorCaptureEnabled(cursor);
            session.StartCapture().map_err(|e| e.message())?;
            Ok(Self {
                device,
                context,
                pool,
                session,
                staging: None,
            })
        }
    }

    fn try_grab(&mut self, wait: Duration) -> Result<Option<Image>, String> {
        let mut newest = None;
        while let Ok(f) = self.pool.TryGetNextFrame() {
            newest = Some(f);
        }
        if newest.is_none() && !wait.is_zero() {
            let deadline = Instant::now() + wait;
            while Instant::now() < deadline {
                if let Ok(f) = self.pool.TryGetNextFrame() {
                    newest = Some(f);
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        let Some(frame) = newest else {
            return Ok(None);
        };
        unsafe {
            let tex: ID3D11Texture2D = frame
                .Surface()
                .and_then(|s| s.cast::<IDirect3DDxgiInterfaceAccess>())
                .and_then(|a| a.GetInterface())
                .map_err(|e| e.message())?;
            let mut desc = D3D11_TEXTURE2D_DESC::default();
            tex.GetDesc(&mut desc);
            let need_new = match &self.staging {
                Some((w, h, _)) => *w != desc.Width || *h != desc.Height,
                None => true,
            };
            if need_new {
                let mut sdesc = desc;
                sdesc.Usage = D3D11_USAGE_STAGING;
                sdesc.BindFlags = 0;
                sdesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
                sdesc.MiscFlags = 0;
                let mut staging = None::<ID3D11Texture2D>;
                self.device
                    .CreateTexture2D(&sdesc, None, Some(&mut staging))
                    .map_err(|e| e.message())?;
                self.staging = Some((desc.Width, desc.Height, staging.ok_or("staging missing")?));
            }
            let staging = &self.staging.as_ref().unwrap().2;
            self.context.CopyResource(staging, &tex);
            let mut map = D3D11_MAPPED_SUBRESOURCE::default();
            self.context
                .Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut map))
                .map_err(|e| e.message())?;
            let content = frame.ContentSize().unwrap_or(windows::Graphics::SizeInt32 {
                Width: desc.Width as i32,
                Height: desc.Height as i32,
            });
            let w = (content.Width.max(1) as u32).min(desc.Width);
            let h = (content.Height.max(1) as u32).min(desc.Height);
            let mut img = Image::new(w, h);
            let pitch = map.RowPitch as usize;
            let row_bytes = (w * 4) as usize;
            let base = map.pData as *const u8;
            for y in 0..h as usize {
                std::ptr::copy_nonoverlapping(
                    base.add(y * pitch),
                    img.px.as_mut_ptr().add(y * row_bytes),
                    row_bytes,
                );
            }
            self.context.Unmap(staging, 0);
            Ok(Some(img))
        }
    }
}

impl Drop for PersistentWgc {
    fn drop(&mut self) {
        let _ = self.session.Close();
        let _ = self.pool.Close();
    }
}

#[derive(Clone, Debug)]
pub struct StreamFrame {
    pub seq: u64,
    pub screen_rect: Rect,
    pub width: u32,
    pub height: u32,
    pub jpeg: Vec<u8>,
    pub diff: f32,
    pub private_masked: usize,
    pub captured_at: Instant,
}

pub enum FramePoll {
    Frame(StreamFrame),
    Unchanged,
}

pub struct ScreenStream {
    monitor: Monitor,
    max_edge: u32,
    jpeg_quality: u8,
    diff_threshold: f32,
    wgc: Option<PersistentWgc>,
    /// The capture is opened at the first frame: most commands never look at the screen, and
    /// opening it (a D3D device and a capture session) held every one of them back.
    wgc_asked: bool,
    encoder: WicEncoder,
    privacy: PrivacyGuard,
    last_thumb: Option<[u8; THUMB_LEN]>,
    last_masked: Option<Image>,
    seq: u64,
}

/// 320 px of a 100% screen round `(px, py)`, shown at 448 with a red ring on the spot.
pub fn ring_spot(img: &Image, px: i32, py: i32, scale: u32) -> Image {
    const OUT: usize = 448;
    let side = ((320.0 * f64::from(scale) / 100.0) as i32).min(img.w as i32).min(img.h as i32).max(32);
    let (rx, ry) = (px.clamp(0, img.w as i32 - 1), py.clamp(0, img.h as i32 - 1));
    let l = (rx - side / 2).clamp(0, img.w as i32 - side) as f32;
    let t = (ry - side / 2).clamp(0, img.h as i32 - side) as f32;
    let k = side as f32 / OUT as f32;
    let (cx, cy) = ((rx as f32 - l) / k, (ry as f32 - t) / k);
    let mut out = Image::new(OUT as u32, OUT as u32);
    let at = |x: usize, y: usize, c: usize| f32::from(img.px[(y.min(img.h as usize - 1) * img.w as usize + x.min(img.w as usize - 1)) * 4 + c]);
    for y in 0..OUT {
        for x in 0..OUT {
            let i = (y * OUT + x) * 4;
            let from = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
            if (24.0..=28.0).contains(&from) {
                out.px[i..i + 4].copy_from_slice(&[0, 0, 255, 255]);
                continue;
            }
            let (sx, sy) = (l + (x as f32 + 0.5) * k - 0.5, t + (y as f32 + 0.5) * k - 0.5);
            let (sx, sy) = (sx.max(0.0), sy.max(0.0));
            let (x0, y0, fx, fy) = (sx as usize, sy as usize, sx.fract(), sy.fract());
            for c in 0..3 {
                let top = at(x0, y0, c) * (1.0 - fx) + at(x0 + 1, y0, c) * fx;
                let low = at(x0, y0 + 1, c) * (1.0 - fx) + at(x0 + 1, y0 + 1, c) * fx;
                out.px[i + c] = (top * (1.0 - fy) + low * fy).round() as u8;
            }
            out.px[i + 3] = 255;
        }
    }
    out
}

impl ScreenStream {
    pub fn open(
        monitor_index: usize,
        max_edge: u32,
        jpeg_quality: u8,
        extra_private: Vec<String>,
    ) -> Result<Self, String> {
        let mons = monitors();
        let monitor = mons
            .get(monitor_index)
            .or_else(|| mons.first())
            .cloned()
            .ok_or("no monitors found")?;
        let encoder = WicEncoder::new()?;
        let privacy = PrivacyGuard::new(extra_private);
        Ok(Self {
            monitor,
            max_edge,
            jpeg_quality,
            diff_threshold: 0.006,
            wgc: None,
            wgc_asked: false,
            encoder,
            privacy,
            last_thumb: None,
            last_masked: None,
            seq: 0,
        })
    }

    pub fn monitor(&self) -> &Monitor {
        &self.monitor
    }

    pub fn using_wgc(&mut self) -> bool {
        self.open_capture();
        self.wgc.is_some()
    }

    pub fn max_edge(&self) -> u32 {
        self.max_edge
    }

    pub fn set_max_edge(&mut self, px: u32) {
        self.max_edge = px;
    }

    fn open_capture(&mut self) {
        if !self.wgc_asked {
            self.wgc_asked = true;
            self.wgc = PersistentWgc::open(HMONITOR(self.monitor.hmon as *mut _), true).ok();
        }
    }

    /// Look at another monitor from the next frame on (the one the command is about).
    pub fn watch(&mut self, monitor: &Monitor) {
        if monitor.hmon == self.monitor.hmon && monitor.rect == self.monitor.rect {
            return;
        }
        self.monitor = monitor.clone();
        self.wgc = None;
        self.wgc_asked = false;
        self.last_thumb = None;
        self.last_masked = None;
    }

    pub fn next_frame(&mut self, force: bool) -> Result<FramePoll, String> {
        ensure_desktop_ready()?;
        self.open_capture();
        let mut img = if let Some(wgc) = self.wgc.as_mut() {
            let wait = if force && self.last_thumb.is_none() {
                Duration::from_millis(80)
            } else if force {
                Duration::from_millis(4)
            } else {
                Duration::ZERO
            };
            match wgc.try_grab(wait)? {
                Some(i) => i,
                None if force => {
                    // C3 + M1 fix: never return stale unmasked WGC pixels; reuse already-masked
                    // frame if available, or fall back to fresh GDI capture (which gets masked below).
                    if let Some(prev_masked) = &self.last_masked {
                        prev_masked.clone()
                    } else {
                        grab_screen_gdi(self.monitor.rect)?
                    }
                }
                None => return Ok(FramePoll::Unchanged),
            }
        } else {
            grab_screen_gdi(self.monitor.rect)?
        };

        let private_masked = self.privacy.mask_image(&mut img, self.monitor.rect);
        let thumb = thumbnail(&img);
        let diff = match &self.last_thumb {
            Some(prev) => frame_diff(prev, &thumb),
            None => 1.0,
        };
        if !force && diff < self.diff_threshold {
            return Ok(FramePoll::Unchanged);
        }
        let (raw_tw, raw_th) = fit(img.w, img.h, self.max_edge);
        // Align to Qwen3-VL / GUI-Owl-1.5 32-px ViT patch stride (16px * 2x2 merge) so llama-server skips rescaling.
        let tw = ((raw_tw / 32).max(1) * 32).min(img.w);
        let th = ((raw_th / 32).max(1) * 32).min(img.h);
        let scaled = if tw != img.w || th != img.h {
            downscale_fast(&img, tw, th)
        } else {
            let mut copy = img.clone();
            for p in copy.px.as_chunks_mut::<4>().0 {
                p[3] = 255;
            }
            copy
        };
        let jpeg = self.encoder.encode_jpeg(&scaled, self.jpeg_quality)?;
        self.last_masked = Some(img);
        self.last_thumb = Some(thumb);
        self.seq += 1;
        Ok(FramePoll::Frame(StreamFrame {
            seq: self.seq,
            screen_rect: self.monitor.rect,
            width: scaled.w,
            height: scaled.h,
            jpeg,
            diff,
            private_masked,
            captured_at: Instant::now(),
        }))
    }

    /// Produce a Set-of-Mark annotated JPEG of the latest captured screen frame (used on stuck/retry turns).
    pub fn som_jpeg_for(&self, elements: &[crate::ground::UiElement]) -> Result<(Vec<u8>, String), String> {
        let raw = self
            .last_masked
            .as_ref()
            .ok_or("no cached screen image for SoM")?;
        let (raw_tw, raw_th) = fit(raw.w, raw.h, self.max_edge);
        let tw = ((raw_tw / 32).max(1) * 32).min(raw.w);
        let th = ((raw_th / 32).max(1) * 32).min(raw.h);
        let scaled = if tw != raw.w || th != raw.h {
            downscale_fast(raw, tw, th)
        } else {
            raw.clone()
        };
        let (marked, legend) = crate::som::annotate_som(&scaled, elements);
        let jpeg = self.encoder.encode_jpeg(&marked, self.jpeg_quality)?;
        Ok((jpeg, legend))
    }

    /// The spot `(px, py)` close up, a red ring round it: what the model is asked about before a
    /// click there.
    pub fn ringed(&self, px: i32, py: i32) -> Result<Vec<u8>, String> {
        let img = self.last_masked.as_ref().ok_or("no cached screen image")?;
        let mon = self.monitor.rect;
        self.encoder.encode_jpeg(&ring_spot(img, px - mon.l, py - mon.t, self.monitor.scale), 85)
    }

    /// Crop a crisp full-native-res patch (aligned to 28 px) around screen point `(px, py)`
    /// from the already-privacy-masked WGC buffer in <3 ms for 2x Zoom-In Refinement.
    pub fn crop_around(&self, px: i32, py: i32, size_px: u32) -> Result<(Vec<u8>, Rect), String> {
        let img = self
            .last_masked
            .as_ref()
            .ok_or("no cached screen image for zoom crop")?;
        let mon = self.monitor.rect;
        let cw = ((size_px / 32).max(4) * 32).min(img.w) as i32;
        let ch = ((size_px / 32).max(4) * 32).min(img.h) as i32;
        let rx = (px - mon.l).clamp(0, img.w as i32 - 1);
        let ry = (py - mon.t).clamp(0, img.h as i32 - 1);
        let l = (rx - cw / 2).clamp(0, (img.w as i32 - cw).max(0));
        let t = (ry - ch / 2).clamp(0, (img.h as i32 - ch).max(0));
        let mut out = Image::new(cw as u32, ch as u32);
        let src_stride = (img.w as usize) * 4;
        let dst_stride = (cw as usize) * 4;
        for row in 0..ch as usize {
            let sy = (t as usize) + row;
            let s0 = sy * src_stride + (l as usize) * 4;
            let d0 = row * dst_stride;
            out.px[d0..d0 + dst_stride].copy_from_slice(&img.px[s0..s0 + dst_stride]);
        }
        for p in out.px.as_chunks_mut::<4>().0 {
            p[3] = 255;
        }
        let jpeg = self.encoder.encode_jpeg(&out, 84)?;
        let screen_crop = Rect::new(mon.l + l, mon.t + t, mon.l + l + cw, mon.t + t + ch);
        Ok((jpeg, screen_crop))
    }

    /// OpenDive settle wait: after actions mutate the screen, wait briefly for a visual change
    /// and then one quiet poll so animations settle without wasted fixed sleeps.
    /// Returns `true` if the screen visually changed.
    pub fn wait_until_settled(&mut self, max_wait: Duration) -> bool {
        let start = Instant::now();
        let mut saw_change = false;
        let mut quiet_polls = 0u8;
        while start.elapsed() < max_wait {
            match self.next_frame(false) {
                Ok(FramePoll::Frame(_)) => {
                    saw_change = true;
                    quiet_polls = 0;
                }
                Ok(FramePoll::Unchanged) => {
                    if saw_change {
                        quiet_polls += 1;
                        if quiet_polls >= 2 {
                            return true;
                        }
                    }
                }
                Err(_) => return saw_change,
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        saw_change
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downscale_and_diff_work() {
        let mut a = Image::new(200, 100);
        a.fill(Rect::new(0, 0, 200, 100), [30, 80, 160]);
        let small = downscale_fast(&a, 100, 50);
        assert_eq!((small.w, small.h), (100, 50));
        assert_eq!(&small.px[0..4], &[30, 80, 160, 255]);
        let ta = thumbnail(&a);
        let mut b = a.clone();
        b.fill(Rect::new(0, 0, 100, 100), [250, 250, 250]);
        assert!(frame_diff(&ta, &thumbnail(&b)) > 0.2);
    }

    /// A thread on a desktop of its own (no shell there) is told what is in front on the screen
    /// the owner sees, not that its own desktop is busy.
    #[test]
    fn a_hidden_desktop_asks_about_the_screen_the_owner_sees() {
        use windows::Win32::System::StationsAndDesktops::{
            CloseDesktop, CreateDesktopW, DESKTOP_CONTROL_FLAGS, GetThreadDesktop, SetThreadDesktop,
        };
        use windows::Win32::System::Threading::GetCurrentThreadId;
        if !input_desktop_open() || !on_input_desktop() {
            return; // a locked session, or a test run that is itself off the input desktop
        }
        let here = is_fullscreen_game();
        let name: Vec<u16> = format!("clippy-clappy-test-{}\0", std::process::id()).encode_utf16().collect();
        let there = std::thread::spawn(move || unsafe {
            let own = GetThreadDesktop(GetCurrentThreadId()).unwrap();
            // GENERIC_ALL
            let hidden = CreateDesktopW(
                windows::core::PCWSTR(name.as_ptr()),
                windows::core::PCWSTR::null(),
                None,
                DESKTOP_CONTROL_FLAGS(0),
                0x1000_0000,
                None,
            )
            .unwrap();
            SetThreadDesktop(hidden).unwrap();
            let seen = (on_input_desktop(), is_fullscreen_game());
            SetThreadDesktop(own).unwrap();
            let _ = CloseDesktop(hidden);
            seen
        })
        .join()
        .unwrap();
        assert!(!there.0, "a desktop of its own is not the input desktop");
        assert_eq!(there.1, here, "the answer is the input desktop's");
    }
}

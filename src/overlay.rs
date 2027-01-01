//! Standalone pure-Win32 DPI-aware click-through layered overlay (zero external UI framework):
//! - Top-center status pill (Ready / Acting / Paused / Stopped, the last result, live voice bars)
//! - Crisp vector annotations (boxes, circles, arrows, labels) and expanding click ripples
//! - Excluded from screen capture (`WDA_EXCLUDEFROMCAPTURE`) so models never hallucinate over it
//! - Automatically stows off-screen while a fullscreen game is active.

use crate::capture::{Image, Rect, WicEncoder, is_fullscreen_game};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use crate::draw::{Mark, Scene};
use crate::ink;
use std::sync::Arc;
use tiny_skia::{Color, FillRule, LineCap, LineJoin, Paint, PathBuilder, PixmapMut, Stroke, Transform};
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, SIZE, WPARAM};
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::PCWSTR;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StatusMode {
    Connecting,
    Listening,
    Acting,
    Paused,
    Stopped,
}

impl StatusMode {
    fn label(&self) -> &'static str {
        match self {
            Self::Connecting => "Connecting",
            // Idle and ready: the microphone is not open unless voice is on.
            Self::Listening => "Ready",
            Self::Acting => "Acting",
            Self::Paused => "Paused",
            Self::Stopped => "Stopped",
        }
    }

    fn dot_rgb(&self) -> (u8, u8, u8) {
        match self {
            Self::Connecting => (148, 163, 184),
            Self::Listening => (56, 189, 248),
            Self::Acting => (52, 211, 153),
            Self::Paused => (251, 191, 36),
            Self::Stopped => (248, 113, 113),
        }
    }
}

/// One polyline stroke: `(points, rgb, logical_width_px)`.
pub type InkStroke = (Vec<(i32, i32)>, (u8, u8, u8), f32);

#[derive(Clone, Debug)]
pub enum Shape {
    Box {
        rect: Rect,
        label: Option<String>,
        rgb: (u8, u8, u8),
    },
    Circle {
        cx: i32,
        cy: i32,
        radius: i32,
        label: Option<String>,
        rgb: (u8, u8, u8),
    },
    Arrow {
        from: (i32, i32),
        to: (i32, i32),
        label: Option<String>,
        rgb: (u8, u8, u8),
    },
    /// Something the user asked to have marked, drawn round `rect` as by hand. `from`: where an
    /// arrow starts (else beside what it points at).
    Mark {
        mark: Mark,
        rect: Rect,
        from: Option<(i32, i32)>,
        rgb: (u8, u8, u8),
    },
    /// A drawing: `k` screen pixels a unit, its top-left corner at `at`.
    Drawing {
        scene: Arc<Scene>,
        k: f32,
        at: (f32, f32),
    },
    /// Floating Skydive-style on-screen text or sticky note card anchored at `(x, y)` (center).
    Text {
        text: String,
        x: i32,
        y: i32,
        size_px: f32,
        rgb: (u8, u8, u8),
        card: bool,
    },
    /// Numbered step badge + pill callout + animated curved arrow pointing at `anchor`.
    Callout {
        anchor: Rect,
        from: (i32, i32),
        text: String,
        number: Option<u32>,
        rgb: (u8, u8, u8),
    },
    /// Multi-step animated Skydive workflow / flowchart diagram inside `area`.
    Workflow {
        title: String,
        steps: Vec<String>,
        area: Rect,
        rgb: (u8, u8, u8),
    },
    /// Arbitrary multi-stroke vector paths drawn stroke-by-stroke on the overlay.
    Polyline {
        strokes: Vec<InkStroke>,
        label: Option<String>,
    },
}

impl Shape {
    /// Drawn stroke by stroke: how long that takes. 0: it is there at once.
    fn takes_ms(&self) -> f32 {
        match self {
            Shape::Mark { .. } => MARK_MS,
            Shape::Drawing { scene, .. } => scene.takes_ms(),
            Shape::Text { .. } => 140.0,
            Shape::Callout { .. } => 300.0,
            Shape::Workflow { steps, .. } => 360.0 + 110.0 * steps.len().min(8) as f32,
            Shape::Polyline { .. } => 360.0,
            _ => 0.0,
        }
    }

    fn by_hand(&self) -> bool {
        self.takes_ms() > 0.0
    }
}

/// How long a mark takes to draw, and how long the drawn ones take to go.
const MARK_MS: f32 = 260.0;
const GO_MS: f32 = 220.0;

struct LiveShape {
    shape: Shape,
    born: Instant,
    expires: Instant,
}

impl LiveShape {
    fn age_ms(&self, now: Instant) -> f32 {
        now.saturating_duration_since(self.born).as_secs_f32() * 1000.0
    }

    /// 1 while it stands, down to 0 as it goes.
    fn alpha(&self, now: Instant) -> f32 {
        if !self.shape.by_hand() {
            return 1.0;
        }
        (self.expires.saturating_duration_since(now).as_secs_f32() * 1000.0 / GO_MS).clamp(0.0, 1.0)
    }

    fn moving(&self, now: Instant) -> bool {
        self.shape.by_hand() && (self.age_ms(now) < self.shape.takes_ms() + 40.0 || self.alpha(now) < 1.0)
    }
}

/// The pen lines of a mark, whole: (lines, pen width at 100 %).
fn mark_lines(mark: Mark, r: Rect, from: Option<(i32, i32)>, scale: f32) -> (Vec<Vec<(f32, f32)>>, f32) {
    let (l, t, rr, b) = (r.l as f32, r.t as f32, r.r as f32, r.b as f32);
    let (cx, cy) = (f32::midpoint(l, rr), f32::midpoint(t, b));
    match mark {
        Mark::Ring => {
            // a little past a full turn, the end outside the start: a hand, not a compass
            let (rx, ry) = ((rr - l) * 0.5 * 1.16 + 9.0 * scale, (b - t) * 0.5 * 1.24 + 9.0 * scale);
            let turn = std::f32::consts::TAU * 1.06;
            let line = (0..=96)
                .map(|i| {
                    let q = i as f32 / 96.0;
                    let a = -2.0 + turn * q;
                    let grow = 1.0 + 0.045 * (q - 0.5);
                    (cx + rx * grow * a.cos(), cy + ry * grow * a.sin())
                })
                .collect();
            (vec![line], 4.0)
        }
        Mark::Box => {
            let p = 7.0 * scale;
            let (l, t, rr, b) = (l - p, t - p, rr + p, b + p);
            (vec![vec![(l, t), (rr, t), (rr, b), (l, b), (l, t - 1.0)]], 3.5)
        }
        Mark::Underline => {
            let y = b + 4.0 * scale;
            (vec![vec![(l, y), (f32::midpoint(l, rr), y + 1.5 * scale), (rr, y)]], 4.0)
        }
        Mark::Highlight => (vec![vec![(l, cy), (rr, cy)]], 0.0),
        Mark::Arrow => {
            let (sx, sy) = match from {
                Some((x, y)) => (x as f32, y as f32),
                None => (rr + 90.0 * scale, b + 90.0 * scale),
            };
            // the tip stops just short of the thing's edge
            let (dx, dy) = (cx - sx, cy - sy);
            let d = dx.hypot(dy).max(1.0);
            let edge = ((rr - l) * 0.5 / (dx / d).abs().max(1e-3)).min((b - t) * 0.5 / (dy / d).abs().max(1e-3));
            let stop = (d - edge - 6.0 * scale).max(d * 0.3);
            let (tx, ty) = (sx + dx / d * stop, sy + dy / d * stop);
            let bend = d * 0.09;
            let (mx, my) = (f32::midpoint(sx, tx) - dy / d * bend, f32::midpoint(sy, ty) + dx / d * bend);
            let shaft: Vec<(f32, f32)> = (0..=24)
                .map(|i| {
                    let q = i as f32 / 24.0;
                    let (u, v, w) = ((1.0 - q) * (1.0 - q), 2.0 * q * (1.0 - q), q * q);
                    (u * sx + v * mx + w * tx, u * sy + v * my + w * ty)
                })
                .collect();
            let ang = (ty - my).atan2(tx - mx);
            let head = 22.0 * scale;
            let tip = |a: f32| (tx + head * (ang + a).cos(), ty + head * (ang + a).sin());
            (vec![shaft, vec![tip(2.6), (tx, ty), tip(-2.6)]], 5.0)
        }
    }
}

struct Ripple {
    cx: i32,
    cy: i32,
    label: String,
    started: Instant,
}

enum Cmd {
    Status(StatusMode, String),
    Caption(String),
    AudioLevel(f32),
    Annotate(Shape, Duration),
    ClickRipple(i32, i32, String),
    Clear,
    Shutdown,
}

#[derive(Clone)]
pub struct OverlayHandle {
    tx: Option<mpsc::Sender<Cmd>>,
}

impl OverlayHandle {
    pub fn disabled() -> Self {
        Self { tx: None }
    }
    pub fn set_status(&self, mode: StatusMode, detail: impl Into<String>) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(Cmd::Status(mode, detail.into()));
        }
    }
    pub fn set_caption(&self, text: impl Into<String>) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(Cmd::Caption(text.into()));
        }
    }
    pub fn set_audio_level(&self, level: f32) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(Cmd::AudioLevel(level.clamp(0.0, 1.0)));
        }
    }
    pub fn annotate(&self, shape: Shape, ttl: Duration) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(Cmd::Annotate(shape, ttl));
        }
    }
    pub fn click_ripple(&self, x: i32, y: i32, label: impl Into<String>) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(Cmd::ClickRipple(x, y, label.into()));
        }
    }
    pub fn clear(&self) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(Cmd::Clear);
        }
    }
    /// False: nothing sent here is ever drawn (`--no-overlay`).
    pub fn draws(&self) -> bool {
        self.tx.is_some()
    }
}

pub struct ClappyOverlay {
    handle: OverlayHandle,
    thread: Option<JoinHandle<()>>,
}

impl ClappyOverlay {
    pub fn start(monitor: Rect, dpi_scale_pct: u32) -> Self {
        Self::open(monitor, dpi_scale_pct, true)
    }

    /// The marks and drawings alone, with no status pill: for a program that shows the status in
    /// its own window (`--rpc --no-overlay`). No window is made before the first thing to draw.
    pub fn marks_only(monitor: Rect, dpi_scale_pct: u32) -> Self {
        Self::open(monitor, dpi_scale_pct, false)
    }

    fn open(monitor: Rect, dpi_scale_pct: u32, with_pill: bool) -> Self {
        let scale = (dpi_scale_pct as f32 / 100.0).clamp(1.0, 3.0);
        let (tx, rx) = mpsc::channel::<Cmd>();
        let thread = std::thread::Builder::new()
            .name("clappy-overlay".into())
            .spawn(move || overlay_thread(monitor, scale, with_pill, rx))
            .ok();
        Self {
            handle: OverlayHandle {
                tx: thread.is_some().then_some(tx),
            },
            thread,
        }
    }

    pub fn disabled() -> Self {
        Self {
            handle: OverlayHandle::disabled(),
            thread: None,
        }
    }

    pub fn handle(&self) -> OverlayHandle {
        self.handle.clone()
    }
}

impl Drop for ClappyOverlay {
    fn drop(&mut self) {
        if let Some(tx) = &self.handle.tx {
            let _ = tx.send(Cmd::Shutdown);
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

pub fn parse_color(name: Option<&str>) -> (u8, u8, u8) {
    match name.unwrap_or("cyan").trim().to_ascii_lowercase().as_str() {
        "green" | "emerald" => (52, 211, 153),
        "amber" | "yellow" | "orange" => (251, 191, 36),
        "red" | "coral" => (248, 113, 113),
        "purple" | "violet" => (192, 132, 252),
        "white" => (248, 250, 252),
        _ => (56, 189, 248),
    }
}

#[inline]
fn bgra(r: u8, g: u8, b: u8, a: u8) -> Color {
    Color::from_rgba8(b, g, r, a)
}

fn rounded_rect(x: f32, y: f32, w: f32, h: f32, r: f32) -> Option<tiny_skia::Path> {
    let r = r.min(w * 0.5).min(h * 0.5).max(0.0);
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x + w - r, y);
    pb.quad_to(x + w, y, x + w, y + r);
    pb.line_to(x + w, y + h - r);
    pb.quad_to(x + w, y + h, x + w - r, y + h);
    pb.line_to(x + r, y + h);
    pb.quad_to(x, y + h, x, y + h - r);
    pb.line_to(x, y + r);
    pb.quad_to(x, y, x + r, y);
    pb.close();
    pb.finish()
}

// ---------------------------------------------------------------------------------------------
// Crisp pure-GDI ClearType text measurer + rasterizer -> premultiplied BGRA
// ---------------------------------------------------------------------------------------------

struct TextRaster {
    dc: HDC,
    /// Fonts by pixel height: the pill is drawn 30 times a second while voice is on, and made
    /// a new GDI font for each measure and draw.
    fonts: std::cell::RefCell<Vec<(i32, HFONT)>>,
}

impl TextRaster {
    fn new() -> Option<Self> {
        let dc = unsafe { CreateCompatibleDC(None) };
        if dc.0.is_null() {
            None
        } else {
            Some(Self { dc, fonts: std::cell::RefCell::new(Vec::new()) })
        }
    }

    fn font(&self, px_size: f32) -> HFONT {
        let key = px_size.round() as i32;
        let mut fonts = self.fonts.borrow_mut();
        if let Some((_, f)) = fonts.iter().find(|(k, _)| *k == key) {
            return *f;
        }
        let f = Self::make_font(px_size);
        fonts.push((key, f));
        f
    }

    fn make_font(px_size: f32) -> HFONT {
        let lf = LOGFONTW {
            lfHeight: -(px_size.round() as i32),
            lfWeight: 600,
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
        unsafe { CreateFontIndirectW(&lf) }
    }

    fn measure_width(&self, text: &str, px_size: f32) -> i32 {
        if text.is_empty() {
            return 0;
        }
        let wide: Vec<u16> = text.encode_utf16().collect();
        unsafe {
            let old = SelectObject(self.dc, self.font(px_size).into());
            let mut sz = SIZE::default();
            let _ = GetTextExtentPoint32W(self.dc, &wide, &mut sz);
            SelectObject(self.dc, old);
            sz.cx + 2
        }
    }

    /// Render single-line antialiased text vertically centered inside `(x, y, max_w, box_h)` into a
    /// premultiplied BGRA surface.
    #[allow(clippy::too_many_arguments)]
    fn draw_into(
        &self,
        dst: &mut [u8],
        dst_w: usize,
        dst_h: usize,
        x: i32,
        y: i32,
        max_w: i32,
        box_h: i32,
        text: &str,
        px_size: f32,
        rgb: (u8, u8, u8),
    ) {
        if text.is_empty() || max_w <= 8 || box_h <= 4 {
            return;
        }
        let rw = max_w;
        let rh = box_h;
        unsafe {
            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: rw,
                    biHeight: -rh,
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut bits = std::ptr::null_mut();
            let Ok(bmp) = CreateDIBSection(Some(self.dc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0)
            else {
                return;
            };
            let old_bmp = SelectObject(self.dc, bmp.into());
            let pixels = std::slice::from_raw_parts_mut(bits as *mut u8, (rw * rh * 4) as usize);
            pixels.fill(0);

            let _ = SetBkMode(self.dc, TRANSPARENT);
            let _ = SetTextColor(self.dc, windows::Win32::Foundation::COLORREF(0x00FF_FFFF));
            let old_font = SelectObject(self.dc, self.font(px_size).into());
            let mut wide: Vec<u16> = text.encode_utf16().collect();
            let mut draw_rc = windows::Win32::Foundation::RECT {
                left: 0,
                top: 0,
                right: rw,
                bottom: rh,
            };
            let _ = DrawTextW(
                self.dc,
                &mut wide,
                &mut draw_rc,
                DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX,
            );
            let _ = GdiFlush();

            for sy in 0..rh {
                let dy = y + sy;
                if dy < 0 || dy as usize >= dst_h {
                    continue;
                }
                for sx in 0..rw {
                    let dx = x + sx;
                    if dx < 0 || dx as usize >= dst_w {
                        continue;
                    }
                    let si = (sy as usize * rw as usize + sx as usize) * 4;
                    let cov = (u32::from(pixels[si])
                        + u32::from(pixels[si + 1])
                        + u32::from(pixels[si + 2]))
                        / 3;
                    if cov == 0 {
                        continue;
                    }
                    let di = (dy as usize * dst_w + dx as usize) * 4;
                    let sb = (u32::from(rgb.2) * cov + 127) / 255;
                    let sg = (u32::from(rgb.1) * cov + 127) / 255;
                    let sr = (u32::from(rgb.0) * cov + 127) / 255;
                    let inv = 255 - cov;
                    dst[di] = (sb + (u32::from(dst[di]) * inv + 127) / 255).min(255) as u8;
                    dst[di + 1] = (sg + (u32::from(dst[di + 1]) * inv + 127) / 255).min(255) as u8;
                    dst[di + 2] = (sr + (u32::from(dst[di + 2]) * inv + 127) / 255).min(255) as u8;
                    dst[di + 3] = (cov + (u32::from(dst[di + 3]) * inv + 127) / 255).min(255) as u8;
                }
            }

            SelectObject(self.dc, old_font);
            SelectObject(self.dc, old_bmp);
            let _ = DeleteObject(bmp.into());
        }
    }
}

impl Drop for TextRaster {
    fn drop(&mut self) {
        unsafe {
            for (_, f) in self.fonts.borrow_mut().drain(..) {
                let _ = DeleteObject(f.into());
            }
            let _ = DeleteDC(self.dc);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Pure Win32 Layered Surface Window
// ---------------------------------------------------------------------------------------------

struct LayeredWin {
    hwnd: HWND,
    dc: HDC,
    bmp: HBITMAP,
    old: HGDIOBJ,
    bits: *mut u8,
    w: i32,
    h: i32,
    visible: bool,
}

impl LayeredWin {
    fn create(title: &str) -> Option<Self> {
        unsafe extern "system" fn proc(h: HWND, m: u32, w: WPARAM, l: LPARAM) -> LRESULT {
            if m == WM_MOUSEACTIVATE {
                return LRESULT(MA_NOACTIVATE as isize);
            }
            unsafe { DefWindowProcW(h, m, w, l) }
        }
        let cls: Vec<u16> = "ClippyClappyOverlay\0".encode_utf16().collect();
        let tit: Vec<u16> = format!("{title}\0").encode_utf16().collect();
        unsafe {
            let inst = GetModuleHandleW(None).unwrap_or_default();
            let wc = WNDCLASSW {
                lpfnWndProc: Some(proc),
                hInstance: inst.into(),
                lpszClassName: PCWSTR(cls.as_ptr()),
                ..Default::default()
            };
            let _ = RegisterClassW(&wc);
            let ex = WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT;
            let hwnd = CreateWindowExW(
                ex,
                PCWSTR(cls.as_ptr()),
                PCWSTR(tit.as_ptr()),
                WS_POPUP,
                -30000,
                -30000,
                4,
                4,
                None,
                None,
                Some(inst.into()),
                None,
            )
            .ok()?;
            // A test that looks at what was drawn sets this; the model must never see our own ink.
            if std::env::var_os("CLIPPY_CLAPPY_SHOW_IN_CAPTURE").is_none() {
                let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
            }
            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            let dc = CreateCompatibleDC(None);
            if dc.0.is_null() {
                let _ = DestroyWindow(hwnd);
                return None;
            }
            Some(Self {
                hwnd,
                dc,
                bmp: HBITMAP::default(),
                old: HGDIOBJ::default(),
                bits: std::ptr::null_mut(),
                w: 0,
                h: 0,
                visible: false,
            })
        }
    }

    fn ensure_buf(&mut self, w: i32, h: i32) -> Option<&mut [u8]> {
        if w < 1 || h < 1 {
            return None;
        }
        if self.w != w || self.h != h || self.bits.is_null() {
            unsafe {
                if !self.bmp.0.is_null() {
                    SelectObject(self.dc, self.old);
                    let _ = DeleteObject(self.bmp.into());
                    self.bmp = HBITMAP::default();
                    self.old = HGDIOBJ::default();
                    self.bits = std::ptr::null_mut();
                    self.w = 0;
                    self.h = 0;
                }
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
                let bmp = CreateDIBSection(Some(self.dc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0)
                    .ok()?;
                if bits.is_null() {
                    let _ = DeleteObject(bmp.into());
                    return None;
                }
                self.old = SelectObject(self.dc, bmp.into());
                self.bmp = bmp;
                self.bits = bits.cast();
                self.w = w;
                self.h = h;
            }
        }
        let len = (w as usize).checked_mul(h as usize)?.checked_mul(4)?;
        Some(unsafe { std::slice::from_raw_parts_mut(self.bits, len) })
    }

    fn present(&mut self, x: i32, y: i32) -> bool {
        let dst = POINT { x, y };
        let sz = SIZE { cx: self.w, cy: self.h };
        let src = POINT { x: 0, y: 0 };
        let bf = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };
        unsafe {
            let _ = GdiFlush();
            let ok = UpdateLayeredWindow(
                self.hwnd,
                None,
                Some(&dst),
                Some(&sz),
                Some(self.dc),
                Some(&src),
                windows::Win32::Foundation::COLORREF(0),
                Some(&bf),
                ULW_ALPHA,
            )
            .is_ok();
            if ok {
                let _ = SetWindowPos(
                    self.hwnd,
                    Some(HWND_TOPMOST),
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
                );
                self.visible = true;
            }
            ok
        }
    }

    fn stow(&mut self) {
        if !self.visible {
            return;
        }
        let dst = POINT { x: -30000, y: -30000 };
        let bf = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };
        unsafe {
            let _ = UpdateLayeredWindow(
                self.hwnd,
                None,
                Some(&dst),
                None,
                None,
                None,
                windows::Win32::Foundation::COLORREF(0),
                Some(&bf),
                ULW_ALPHA,
            );
        }
        self.visible = false;
    }
}

impl Drop for LayeredWin {
    fn drop(&mut self) {
        unsafe {
            let _ = DestroyWindow(self.hwnd);
            if !self.bmp.0.is_null() {
                SelectObject(self.dc, self.old);
                let _ = DeleteObject(self.bmp.into());
            }
            let _ = DeleteDC(self.dc);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_pill(
    buf: &mut [u8],
    w: i32,
    h: i32,
    scale: f32,
    mode: &StatusMode,
    text: &str,
    level: f32,
    raster: Option<&TextRaster>,
) {
    buf.fill(0);
    let Some(mut pm) = PixmapMut::from_bytes(buf, w as u32, h as u32) else {
        return;
    };
    let pad = (2.0 * scale).round();
    let (dr, dg, db) = mode.dot_rgb();
    if let Some(p) = rounded_rect(
        pad,
        pad,
        w as f32 - pad * 2.0,
        h as f32 - pad * 2.0,
        (h as f32 - pad * 2.0) * 0.5,
    ) {
        let mut fill = Paint::default();
        fill.set_color(bgra(15, 19, 26, 238));
        fill.anti_alias = true;
        pm.fill_path(&p, &fill, FillRule::Winding, Transform::identity(), None);

        let mut rim = Paint::default();
        rim.set_color(bgra(dr, dg, db, 185));
        rim.anti_alias = true;
        let stroke = Stroke {
            width: (1.75 * scale).max(1.5),
            ..Stroke::default()
        };
        pm.stroke_path(&p, &rim, &stroke, Transform::identity(), None);
    }

    if let Some(c) = PathBuilder::from_circle(20.0 * scale, h as f32 * 0.5, 5.0 * scale) {
        let mut dot = Paint::default();
        dot.set_color(bgra(dr, dg, db, 255));
        dot.anti_alias = true;
        pm.fill_path(&c, &dot, FillRule::Winding, Transform::identity(), None);
    }

    let bar_x0 = w as f32 - 42.0 * scale;
    // No microphone (voice off): no level bars, they would stand for nothing.
    let bars: &[f32] = if level < 0.0 { &[] } else { &[0.45, 0.85, 1.0, 0.75, 0.4] };
    for (i, &s) in bars.iter().enumerate() {
        let bh = ((4.5 + (level * 18.0 * s).min(16.0)) * scale).clamp(3.0 * scale, 18.0 * scale);
        let bx = bar_x0 + i as f32 * (5.5 * scale);
        let by = (h as f32 - bh) * 0.5;
        let mut bp = Paint::default();
        bp.set_color(bgra(dr, dg, db, if level > 0.02 { 235 } else { 85 }));
        bp.anti_alias = true;
        if let Some(r) = rounded_rect(bx, by, 2.8 * scale, bh, 1.3 * scale) {
            pm.fill_path(&r, &bp, FillRule::Winding, Transform::identity(), None);
        }
    }

    if let Some(r) = raster {
        let tx = (34.0 * scale).round() as i32;
        let max_w = (w - (pill_pad(level) * scale).round() as i32).max(60);
        r.draw_into(
            buf,
            w as usize,
            h as usize,
            tx,
            0,
            max_w,
            h,
            text,
            PILL_FONT * scale,
            (241, 245, 249),
        );
    }
}

/// Pill text size, logical px.
const PILL_FONT: f32 = 15.0;
/// `level` before any microphone level arrived: voice is off.
const NO_MIC: f32 = -1.0;

/// Room around the text (logical px): the dot on the left, the level bars (when the
/// microphone is on) or a margin on the right.
fn pill_pad(level: f32) -> f32 {
    if level < 0.0 { 54.0 } else { 84.0 }
}
const PILL_MIN_W: f32 = 180.0;
const PILL_MAX_W: f32 = 640.0;

/// What the pill says: the last result while it is fresh ("Opened Notepad"), else the state
/// and what it is about ("Acting · Click Settings").
fn pill_text(mode: &StatusMode, detail: &str, caption: &str) -> String {
    if !caption.is_empty() {
        caption.to_string()
    } else if detail.is_empty() {
        mode.label().to_string()
    } else {
        format!("{} · {detail}", mode.label())
    }
}

/// The pill is as wide as what it says (logical px), so a short state covers little screen
/// and a long result is not cut at a fixed 420 px.
fn pill_width(text_px: f32, level: f32) -> f32 {
    (text_px + pill_pad(level)).clamp(PILL_MIN_W, PILL_MAX_W)
}

/// How long a result stays in the pill: long enough to read it (about 15 letters a second).
fn caption_ttl(text: &str) -> Duration {
    let ms = 2_000 + 65 * text.chars().count() as u64;
    Duration::from_millis(ms.clamp(3_000, 12_000))
}

/// Word-wrap `text` into lines that fit within `max_w` pixels at `px_size` (capped at `max_lines`).
fn wrap_lines(raster: Option<&TextRaster>, text: &str, px_size: f32, max_w: i32, max_lines: usize) -> Vec<String> {
    let measure = |s: &str| -> i32 {
        raster.map_or_else(|| (s.chars().count() as f32 * px_size * 0.56) as i32, |r| r.measure_width(s, px_size))
    };
    let mut lines: Vec<String> = Vec::new();
    for para in text.lines() {
        let mut cur = String::new();
        for word in para.split_whitespace() {
            let cand = if cur.is_empty() { word.to_string() } else { format!("{cur} {word}") };
            if !cur.is_empty() && measure(&cand) > max_w {
                lines.push(cur);
                cur = word.to_string();
                if lines.len() >= max_lines {
                    return lines;
                }
            } else {
                cur = cand;
            }
        }
        if !cur.is_empty() {
            lines.push(cur);
            if lines.len() >= max_lines {
                return lines;
            }
        }
    }
    if lines.is_empty() && !text.is_empty() {
        lines.push(text.to_string());
    }
    lines
}

/// Draw a subtle glass card (`fill` + colored accent bar + rim) with optional rounded corners.
#[allow(clippy::too_many_arguments)]
fn draw_glass_card(
    pm: &mut PixmapMut<'_>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    rgb: (u8, u8, u8),
    alpha: f32,
    scale: f32,
) {
    let a = alpha.clamp(0.0, 1.0);
    // Soft drop shadow
    if let Some(sh) = rounded_rect(x + 2.0 * scale, y + 4.0 * scale, w, h, r) {
        let mut sp = Paint { anti_alias: true, ..Paint::default() };
        sp.set_color(bgra(0, 0, 0, (115.0 * a) as u8));
        pm.fill_path(&sh, &sp, FillRule::Winding, Transform::identity(), None);
    }
    if let Some(p) = rounded_rect(x, y, w, h, r) {
        let mut fill = Paint { anti_alias: true, ..Paint::default() };
        fill.set_color(bgra(15, 19, 28, (236.0 * a) as u8));
        pm.fill_path(&p, &fill, FillRule::Winding, Transform::identity(), None);
        let mut rim = Paint { anti_alias: true, ..Paint::default() };
        rim.set_color(bgra(rgb.0, rgb.1, rgb.2, (195.0 * a) as u8));
        let st = Stroke { width: (1.75 * scale).max(1.5), ..Stroke::default() };
        pm.stroke_path(&p, &rim, &st, Transform::identity(), None);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_annotations(
    buf: &mut [u8],
    w: i32,
    h: i32,
    origin: (i32, i32),
    scale: f32,
    shapes: &[LiveShape],
    ripples: &[Ripple],
    now: Instant,
    raster: Option<&TextRaster>,
) {
    buf.fill(0);
    let (ox, oy) = origin;
    type LabelTag = (i32, i32, String, (u8, u8, u8));
    /// Deferred rich text draws executed after vector fills (`x, y, max_w, box_h, text, px_size, rgb`).
    type RichText = (i32, i32, i32, i32, String, f32, (u8, u8, u8));
    let mut labels: Vec<LabelTag> = Vec::new();
    let mut rich_texts: Vec<RichText> = Vec::new();
    if let Some(mut pm) = PixmapMut::from_bytes(buf, w as u32, h as u32) {
        for ls in shapes {
            let (age, alpha) = (ls.age_ms(now), ls.alpha(now));
            match &ls.shape {
                Shape::Drawing { scene, k, at } => {
                    let at = (at.0 - ox as f32, at.1 - oy as f32);
                    scene.draw(&mut pm, ink::Look { k: *k, at, ms: age, alpha, bgra: true });
                }
                Shape::Mark { mark, rect, from, rgb } => {
                    let share = ink::ease(age / MARK_MS);
                    let (lines, width) = mark_lines(*mark, *rect, *from, scale);
                    let mut pb = PathBuilder::new();
                    let shaft_share = if lines.len() > 1 { (share * 1.25).min(1.0) } else { share };
                    for (i, l) in lines.iter().enumerate() {
                        let q = if i == 0 { shaft_share } else { ((share - 0.8) * 5.0).clamp(0.0, 1.0) };
                        if q <= 0.0 {
                            continue;
                        }
                        for (n, (x, y)) in ink::part_of_line(l, q).into_iter().enumerate() {
                            let (x, y) = (x - ox as f32, y - oy as f32);
                            if n == 0 { pb.move_to(x, y) } else { pb.line_to(x, y) }
                        }
                    }
                    let Some(p) = pb.finish() else { continue };
                    let pen = |rgb: (u8, u8, u8), a: f32| {
                        let mut pt = Paint { anti_alias: true, ..Paint::default() };
                        pt.set_color(bgra(rgb.0, rgb.1, rgb.2, (a * alpha) as u8));
                        pt
                    };
                    let st = |width: f32, cap: LineCap| Stroke { width, line_cap: cap, line_join: LineJoin::Round, ..Stroke::default() };
                    if *mark == Mark::Highlight {
                        let tall = rect.h() as f32 + 6.0 * scale;
                        pm.stroke_path(&p, &pen(*rgb, 96.0), &st(tall, LineCap::Butt), Transform::identity(), None);
                    } else {
                        // a light edge under the pen: it stands out on any window
                        pm.stroke_path(&p, &pen((255, 255, 255), 205.0), &st((width + 3.0) * scale, LineCap::Round), Transform::identity(), None);
                        pm.stroke_path(&p, &pen(*rgb, 255.0), &st(width * scale, LineCap::Round), Transform::identity(), None);
                    }
                }
                Shape::Box { rect, label, rgb } => {
                    if let Some(p) = rounded_rect(
                        (rect.l - ox) as f32,
                        (rect.t - oy) as f32,
                        rect.w().max(8) as f32,
                        rect.h().max(8) as f32,
                        8.0 * scale,
                    ) {
                        let mut fill = Paint::default();
                        fill.set_color(bgra(rgb.0, rgb.1, rgb.2, 34));
                        fill.anti_alias = true;
                        pm.fill_path(&p, &fill, FillRule::Winding, Transform::identity(), None);
                        let mut st_p = Paint::default();
                        st_p.set_color(bgra(rgb.0, rgb.1, rgb.2, 240));
                        st_p.anti_alias = true;
                        let st = Stroke {
                            width: 2.5 * scale,
                            line_join: LineJoin::Round,
                            ..Stroke::default()
                        };
                        pm.stroke_path(&p, &st_p, &st, Transform::identity(), None);
                    }
                    if let Some(lbl) = label
                        && !lbl.is_empty()
                    {
                        labels.push((rect.l - ox, rect.t - oy - (26.0 * scale) as i32, lbl.clone(), *rgb));
                    }
                }
                Shape::Circle { cx, cy, radius, label, rgb } => {
                    if let Some(p) = PathBuilder::from_circle((cx - ox) as f32, (cy - oy) as f32, (*radius).max(10) as f32) {
                        let mut fill = Paint::default();
                        fill.set_color(bgra(rgb.0, rgb.1, rgb.2, 30));
                        fill.anti_alias = true;
                        pm.fill_path(&p, &fill, FillRule::Winding, Transform::identity(), None);
                        let mut st_p = Paint::default();
                        st_p.set_color(bgra(rgb.0, rgb.1, rgb.2, 240));
                        st_p.anti_alias = true;
                        let st = Stroke { width: 2.5 * scale, ..Stroke::default() };
                        pm.stroke_path(&p, &st_p, &st, Transform::identity(), None);
                    }
                    if let Some(lbl) = label
                        && !lbl.is_empty()
                    {
                        labels.push((cx - ox - 30, cy - oy - radius - (26.0 * scale) as i32, lbl.clone(), *rgb));
                    }
                }
                Shape::Arrow { from, to, label, rgb } => {
                    let (x0, y0) = ((from.0 - ox) as f32, (from.1 - oy) as f32);
                    let (x1, y1) = ((to.0 - ox) as f32, (to.1 - oy) as f32);
                    let mut pb = PathBuilder::new();
                    pb.move_to(x0, y0);
                    pb.line_to(x1, y1);
                    let ang = (y1 - y0).atan2(x1 - x0);
                    let head = 14.0 * scale;
                    pb.move_to(x1, y1);
                    pb.line_to(x1 + head * (ang + 2.65).cos(), y1 + head * (ang + 2.65).sin());
                    pb.move_to(x1, y1);
                    pb.line_to(x1 + head * (ang - 2.65).cos(), y1 + head * (ang - 2.65).sin());
                    if let Some(p) = pb.finish() {
                        let mut st_p = Paint::default();
                        st_p.set_color(bgra(rgb.0, rgb.1, rgb.2, 245));
                        st_p.anti_alias = true;
                        let st = Stroke {
                            width: 3.0 * scale,
                            line_cap: LineCap::Round,
                            line_join: LineJoin::Round,
                            ..Stroke::default()
                        };
                        pm.stroke_path(&p, &st_p, &st, Transform::identity(), None);
                    }
                    if let Some(lbl) = label
                        && !lbl.is_empty()
                    {
                        labels.push((from.0 - ox, from.1 - oy - (30.0 * scale) as i32, lbl.clone(), *rgb));
                    }
                }
                Shape::Text { text, x, y, size_px, rgb, card } => {
                    let appear = ink::ease((age / 140.0).min(1.0)) * alpha;
                    let fs = (*size_px * scale).clamp(14.0, 96.0);
                    let max_text_w = ((w as f32 * 0.62).clamp(240.0 * scale, 760.0 * scale)) as i32;
                    let lines = wrap_lines(raster, text, fs, max_text_w, 5);
                    let line_h = (fs * 1.32).round() as i32;
                    let widest = lines
                        .iter()
                        .map(|l| raster.map_or((l.len() as f32 * fs * 0.56) as i32, |r| r.measure_width(l, fs)))
                        .max()
                        .unwrap_or(60)
                        .min(max_text_w);
                    let pad_x = (18.0 * scale).round() as i32;
                    let pad_y = (12.0 * scale).round() as i32;
                    let bar_w = if *card { (5.0 * scale).round() as i32 } else { 0 };
                    let cw = widest + pad_x * 2 + bar_w + (6.0 * scale) as i32;
                    let ch = lines.len() as i32 * line_h + pad_y * 2;
                    let cx = (x - ox - cw / 2).clamp(8, (w - cw - 8).max(8));
                    let cy = (y - oy - ch / 2).clamp(8, (h - ch - 8).max(8));
                    if *card {
                        draw_glass_card(&mut pm, cx as f32, cy as f32, cw as f32, ch as f32, 12.0 * scale, *rgb, appear, scale);
                        if let Some(bar) = rounded_rect(
                            (cx + (6.0 * scale) as i32) as f32,
                            (cy + (8.0 * scale) as i32) as f32,
                            bar_w as f32,
                            (ch - (16.0 * scale) as i32).max(8) as f32,
                            2.5 * scale,
                        ) {
                            let mut bp = Paint { anti_alias: true, ..Paint::default() };
                            bp.set_color(bgra(rgb.0, rgb.1, rgb.2, (255.0 * appear) as u8));
                            pm.fill_path(&bar, &bp, FillRule::Winding, Transform::identity(), None);
                        }
                    } else if let Some(p) = rounded_rect(cx as f32, cy as f32, cw as f32, ch as f32, 10.0 * scale) {
                        let mut sh = Paint { anti_alias: true, ..Paint::default() };
                        sh.set_color(bgra(10, 14, 22, (165.0 * appear) as u8));
                        pm.fill_path(&p, &sh, FillRule::Winding, Transform::identity(), None);
                    }
                    let txt_rgb = if *card { (248, 250, 252) } else { *rgb };
                    for (i, ln) in lines.into_iter().enumerate() {
                        rich_texts.push((
                            cx + pad_x + bar_w + (4.0 * scale) as i32,
                            cy + pad_y + i as i32 * line_h,
                            widest + 8,
                            line_h,
                            ln,
                            fs,
                            txt_rgb,
                        ));
                    }
                }
                Shape::Callout { anchor, from, text, number, rgb } => {
                    let share = ink::ease((age / 300.0).min(1.0));
                    // Highlight box around anchor
                    let ar = Rect::new(anchor.l - ox, anchor.t - oy, anchor.r - ox, anchor.b - oy);
                    if let Some(bp) = rounded_rect(
                        ar.l as f32 - 4.0 * scale,
                        ar.t as f32 - 4.0 * scale,
                        ar.w().max(12) as f32 + 8.0 * scale,
                        ar.h().max(12) as f32 + 8.0 * scale,
                        8.0 * scale,
                    ) {
                        let mut fill = Paint { anti_alias: true, ..Paint::default() };
                        fill.set_color(bgra(rgb.0, rgb.1, rgb.2, (36.0 * share * alpha) as u8));
                        pm.fill_path(&bp, &fill, FillRule::Winding, Transform::identity(), None);
                        let mut rim = Paint { anti_alias: true, ..Paint::default() };
                        rim.set_color(bgra(rgb.0, rgb.1, rgb.2, (245.0 * share * alpha) as u8));
                        let st = Stroke { width: 2.5 * scale, ..Stroke::default() };
                        pm.stroke_path(&bp, &rim, &st, Transform::identity(), None);
                    }
                    // Curved hand-drawn arrow from pill origin to anchor
                    let (lines, width) = mark_lines(Mark::Arrow, *anchor, Some(*from), scale);
                    let mut pb = PathBuilder::new();
                    let shaft_share = (share * 1.25).min(1.0);
                    for (i, l) in lines.iter().enumerate() {
                        let q = if i == 0 { shaft_share } else { ((share - 0.8) * 5.0).clamp(0.0, 1.0) };
                        if q <= 0.0 { continue; }
                        for (n, (px, py)) in ink::part_of_line(l, q).into_iter().enumerate() {
                            let (px, py) = (px - ox as f32, py - oy as f32);
                            if n == 0 { pb.move_to(px, py) } else { pb.line_to(px, py) }
                        }
                    }
                    if let Some(p) = pb.finish() {
                        let mut halo = Paint { anti_alias: true, ..Paint::default() };
                        halo.set_color(bgra(255, 255, 255, (195.0 * alpha) as u8));
                        let mut ink_p = Paint { anti_alias: true, ..Paint::default() };
                        ink_p.set_color(bgra(rgb.0, rgb.1, rgb.2, (255.0 * alpha) as u8));
                        let st_h = Stroke { width: (width + 2.5) * scale, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Stroke::default() };
                        let st_i = Stroke { width: (width - 0.5).max(3.0) * scale, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Stroke::default() };
                        pm.stroke_path(&p, &halo, &st_h, Transform::identity(), None);
                        pm.stroke_path(&p, &ink_p, &st_i, Transform::identity(), None);
                    }
                    // Pill card with optional numbered badge at `from`
                    let fs = 14.5 * scale;
                    let tw = raster.map_or((text.len() as f32 * fs * 0.56) as i32, |r| r.measure_width(text, fs)).min((300.0 * scale) as i32);
                    let badge_w = if number.is_some() { (30.0 * scale).round() as i32 } else { 0 };
                    let pad_x = (12.0 * scale).round() as i32;
                    let cw = tw + pad_x * 2 + badge_w + 4;
                    let ch = (34.0 * scale).round() as i32;
                    let cx = (from.0 - ox - cw / 2).clamp(6, (w - cw - 6).max(6));
                    let cy = (from.1 - oy - ch / 2).clamp(6, (h - ch - 6).max(6));
                    draw_glass_card(&mut pm, cx as f32, cy as f32, cw as f32, ch as f32, (ch as f32) * 0.5, *rgb, alpha, scale);
                    if let Some(num) = number {
                        let br = 11.0 * scale;
                        let bcx = cx as f32 + pad_x as f32 + br * 0.7;
                        let bcy = cy as f32 + ch as f32 * 0.5;
                        if let Some(cp) = PathBuilder::from_circle(bcx, bcy, br) {
                            let mut cp_p = Paint { anti_alias: true, ..Paint::default() };
                            cp_p.set_color(bgra(rgb.0, rgb.1, rgb.2, (255.0 * alpha) as u8));
                            pm.fill_path(&cp, &cp_p, FillRule::Winding, Transform::identity(), None);
                        }
                        rich_texts.push((
                            (bcx - 5.0 * scale) as i32,
                            cy,
                            (22.0 * scale) as i32,
                            ch,
                            num.to_string(),
                            13.0 * scale,
                            (15, 23, 42),
                        ));
                    }
                    rich_texts.push((
                        cx + pad_x + badge_w,
                        cy,
                        tw + 8,
                        ch,
                        text.clone(),
                        fs,
                        (248, 250, 252),
                    ));
                }
                Shape::Workflow { title, steps, area, rgb } => {
                    if steps.is_empty() {
                        continue;
                    }
                    let n = steps.len().min(8);
                    let cols = if n <= 4 { n } else { n.div_ceil(2) };
                    let rows = n.div_ceil(cols);
                    let gap_x = (42.0 * scale).round() as i32;
                    let gap_y = (36.0 * scale).round() as i32;
                    let max_area_w = (area.w() as f32 * 0.86).clamp(320.0 * scale, 1180.0 * scale) as i32;
                    let card_w = ((max_area_w - gap_x * (cols as i32 - 1)) / cols as i32).clamp((155.0 * scale) as i32, (250.0 * scale) as i32);
                    let card_h = (82.0 * scale).round() as i32;
                    let hdr_h = (36.0 * scale).round() as i32;
                    let grid_w = cols as i32 * card_w + (cols as i32 - 1) * gap_x;
                    let grid_h = rows as i32 * card_h + (rows as i32 - 1) * gap_y;
                    let pad = (22.0 * scale).round() as i32;
                    let panel_w = grid_w + pad * 2;
                    let panel_h = hdr_h + (16.0 * scale) as i32 + grid_h + pad * 2;
                    let px0 = (area.l + (area.w() - panel_w) / 2 - ox).clamp(8, (w - panel_w - 8).max(8));
                    let py0 = (area.t + (area.h() - panel_h) / 2 - oy).clamp(8, (h - panel_h - 8).max(8));

                    // Frosted backdrop panel
                    let p_appear = ink::ease((age / 160.0).min(1.0)) * alpha;
                    if let Some(bg_p) = rounded_rect(px0 as f32, py0 as f32, panel_w as f32, panel_h as f32, 16.0 * scale) {
                        let mut f = Paint { anti_alias: true, ..Paint::default() };
                        f.set_color(bgra(10, 14, 22, (226.0 * p_appear) as u8));
                        pm.fill_path(&bg_p, &f, FillRule::Winding, Transform::identity(), None);
                        let mut rim = Paint { anti_alias: true, ..Paint::default() };
                        rim.set_color(bgra(rgb.0, rgb.1, rgb.2, (160.0 * p_appear) as u8));
                        let st = Stroke { width: 1.8 * scale, ..Stroke::default() };
                        pm.stroke_path(&bg_p, &rim, &st, Transform::identity(), None);
                    }
                    // Title banner
                    let title_fs = 17.0 * scale;
                    rich_texts.push((px0 + pad, py0 + pad / 2, panel_w - pad * 2, hdr_h, title.clone(), title_fs, *rgb));

                    // Step cards & sequential animated connector arrows
                    let step_fs = 13.5 * scale;
                    let mut centers: Vec<(f32, f32, f32, f32)> = Vec::with_capacity(n); // (x, y, w, h)
                    let gx0 = px0 + pad;
                    let gy0 = py0 + pad + hdr_h + (8.0 * scale) as i32;
                    for (i, step_text) in steps.iter().take(n).enumerate() {
                        let r_idx = i / cols;
                        let c_idx = i % cols;
                        let cx = gx0 + c_idx as i32 * (card_w + gap_x);
                        let cy = gy0 + r_idx as i32 * (card_h + gap_y);
                        let delay = 70.0 + i as f32 * 95.0;
                        let a_step = ink::ease(((age - delay) / 170.0).clamp(0.0, 1.0)) * alpha;
                        centers.push((cx as f32, cy as f32, card_w as f32, card_h as f32));
                        if a_step <= 0.01 {
                            continue;
                        }
                        draw_glass_card(&mut pm, cx as f32, cy as f32, card_w as f32, card_h as f32, 11.0 * scale, *rgb, a_step, scale);
                        // Numbered step pill
                        let br = 12.0 * scale;
                        let bcx = cx as f32 + 18.0 * scale;
                        let bcy = cy as f32 + 20.0 * scale;
                        if let Some(cp) = PathBuilder::from_circle(bcx, bcy, br) {
                            let mut cp_p = Paint { anti_alias: true, ..Paint::default() };
                            cp_p.set_color(bgra(rgb.0, rgb.1, rgb.2, (255.0 * a_step) as u8));
                            pm.fill_path(&cp, &cp_p, FillRule::Winding, Transform::identity(), None);
                        }
                        rich_texts.push((
                            (bcx - 4.5 * scale) as i32,
                            (bcy - 11.0 * scale) as i32,
                            (20.0 * scale) as i32,
                            (22.0 * scale) as i32,
                            (i + 1).to_string(),
                            13.0 * scale,
                            (15, 23, 42),
                        ));
                        let wrapped = wrap_lines(raster, step_text, step_fs, card_w - (24.0 * scale) as i32, 2);
                        let lh = (step_fs * 1.3).round() as i32;
                        for (li, line) in wrapped.into_iter().enumerate() {
                            rich_texts.push((
                                cx + (12.0 * scale) as i32,
                                cy + (36.0 * scale) as i32 + li as i32 * lh,
                                card_w - (22.0 * scale) as i32,
                                lh,
                                line,
                                step_fs,
                                (241, 245, 249),
                            ));
                        }
                    }
                    // Connector arrows between consecutive step cards
                    for i in 0..centers.len().saturating_sub(1) {
                        let delay = 130.0 + i as f32 * 95.0;
                        let q = ink::ease(((age - delay) / 170.0).clamp(0.0, 1.0));
                        if q <= 0.01 {
                            continue;
                        }
                        let (x0, y0, w0, h0) = centers[i];
                        let (x1, y1, w1, h1) = centers[i + 1];
                        let same_row = (y0 - y1).abs() < 4.0;
                        let (sx, sy, tx, ty) = if same_row {
                            (x0 + w0 + 3.0 * scale, y0 + h0 * 0.5, x1 - 5.0 * scale, y1 + h1 * 0.5)
                        } else {
                            (x0 + w0 * 0.5, y0 + h0 + 3.0 * scale, x1 + w1 * 0.5, y1 - 5.0 * scale)
                        };
                        let pts = if same_row {
                            vec![(sx, sy), (tx, ty)]
                        } else {
                            let mid_y = f32::midpoint(sy, ty);
                            vec![(sx, sy), (sx, mid_y), (tx, mid_y), (tx, ty)]
                        };
                        let drawn = ink::part_of_line(&pts, q);
                        let mut pb = PathBuilder::new();
                        for (k_i, (ax, ay)) in drawn.iter().enumerate() {
                            if k_i == 0 { pb.move_to(*ax, *ay) } else { pb.line_to(*ax, *ay) }
                        }
                        if q > 0.88 {
                            let head = 9.0 * scale;
                            let (px, py) = pts.get(pts.len().saturating_sub(2)).copied().unwrap_or((sx, sy));
                            let ang = (ty - py).atan2(tx - px);
                            pb.move_to(tx, ty);
                            pb.line_to(tx + head * (ang + 2.6).cos(), ty + head * (ang + 2.6).sin());
                            pb.move_to(tx, ty);
                            pb.line_to(tx + head * (ang - 2.6).cos(), ty + head * (ang - 2.6).sin());
                        }
                        if let Some(p) = pb.finish() {
                            let mut ap = Paint { anti_alias: true, ..Paint::default() };
                            ap.set_color(bgra(rgb.0, rgb.1, rgb.2, (245.0 * alpha) as u8));
                            let st = Stroke { width: 2.8 * scale, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Stroke::default() };
                            pm.stroke_path(&p, &ap, &st, Transform::identity(), None);
                        }
                    }
                }
                Shape::Polyline { strokes, label } => {
                    let q = ink::ease((age / 360.0).min(1.0));
                    for (pts, rgb, width) in strokes {
                        if pts.len() < 2 {
                            continue;
                        }
                        let fpts: Vec<(f32, f32)> = pts.iter().map(|&(px, py)| ((px - ox) as f32, (py - oy) as f32)).collect();
                        let drawn = ink::part_of_line(&fpts, q);
                        let mut pb = PathBuilder::new();
                        for (k_i, &(px, py)) in drawn.iter().enumerate() {
                            if k_i == 0 { pb.move_to(px, py) } else { pb.line_to(px, py) }
                        }
                        if let Some(p) = pb.finish() {
                            let w_px = (*width).clamp(1.5, 16.0) * scale;
                            let mut halo = Paint { anti_alias: true, ..Paint::default() };
                            halo.set_color(bgra(255, 255, 255, (195.0 * alpha) as u8));
                            let mut ink_p = Paint { anti_alias: true, ..Paint::default() };
                            ink_p.set_color(bgra(rgb.0, rgb.1, rgb.2, (255.0 * alpha) as u8));
                            let st_h = Stroke { width: w_px + 2.5 * scale, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Stroke::default() };
                            let st_i = Stroke { width: w_px, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Stroke::default() };
                            pm.stroke_path(&p, &halo, &st_h, Transform::identity(), None);
                            pm.stroke_path(&p, &ink_p, &st_i, Transform::identity(), None);
                        }
                    }
                    if let Some(lbl) = label
                        && !lbl.is_empty()
                        && let Some(&(fx, fy)) = strokes.first().and_then(|s| s.0.first())
                    {
                        labels.push((fx - ox, fy - oy - (28.0 * scale) as i32, lbl.clone(), (56, 189, 248)));
                    }
                }
            }
        }
        for r in ripples {
            let t = (now.saturating_duration_since(r.started).as_secs_f32() / 0.55).clamp(0.0, 1.0);
            let alpha = ((1.0 - t) * 235.0) as u8;
            let rad = (10.0 + t * 26.0) * scale;
            let (cx, cy) = ((r.cx - ox) as f32, (r.cy - oy) as f32);
            if let Some(p) = PathBuilder::from_circle(cx, cy, rad) {
                let mut sp = Paint::default();
                sp.set_color(bgra(52, 211, 153, alpha));
                sp.anti_alias = true;
                let st = Stroke { width: 2.5 * scale * (1.0 - t * 0.4), ..Stroke::default() };
                pm.stroke_path(&p, &sp, &st, Transform::identity(), None);
            }
            if let Some(dp) = PathBuilder::from_circle(cx, cy, 4.0 * scale) {
                let mut fp = Paint::default();
                fp.set_color(bgra(52, 211, 153, alpha));
                fp.anti_alias = true;
                pm.fill_path(&dp, &fp, FillRule::Winding, Transform::identity(), None);
            }
            if t < 0.75 && !r.label.is_empty() {
                labels.push((r.cx - ox + (14.0 * scale) as i32, r.cy - oy - (24.0 * scale) as i32, r.label.clone(), (52, 211, 153)));
            }
        }
    }
    if let Some(r) = raster {
        for (tx, ty, max_w, box_h, txt, fs, rgb) in rich_texts {
            r.draw_into(buf, w as usize, h as usize, tx, ty, max_w.max(12), box_h.max(8), &txt, fs, rgb);
        }
        let tag_fs = 13.0 * scale;
        let pad_x = (9.0 * scale).round() as i32;
        for (tx, ty, txt, rgb) in labels {
            let tw = r.measure_width(&txt, tag_fs);
            let pw = (tw + pad_x * 2).clamp((44.0 * scale) as i32, (260.0 * scale) as i32);
            let ph = (24.0 * scale).round() as i32;
            let px = tx.clamp(4, (w - pw - 4).max(4));
            let py = ty.clamp(4, (h - ph - 4).max(4));
            if let Some(mut pm) = PixmapMut::from_bytes(buf, w as u32, h as u32)
                && let Some(rr) = rounded_rect(px as f32, py as f32, pw as f32, ph as f32, 6.0 * scale)
            {
                let mut p = Paint::default();
                p.set_color(bgra(rgb.0, rgb.1, rgb.2, 238));
                p.anti_alias = true;
                pm.fill_path(&rr, &p, FillRule::Winding, Transform::identity(), None);
            }
            r.draw_into(
                buf,
                w as usize,
                h as usize,
                px + pad_x,
                py,
                (pw - pad_x * 2).max(16),
                ph,
                &txt,
                tag_fs,
                (15, 23, 42),
            );
        }
    }
}

fn union_bounds(shapes: &[LiveShape], ripples: &[Ripple], monitor: Rect, scale: f32) -> Option<Rect> {
    let pad = (44.0 * scale) as i32;
    let tag_w = (230.0 * scale) as i32;
    let mut b: Option<Rect> = None;
    let mut add = |r: Rect| {
        b = Some(match b {
            None => r,
            Some(c) => Rect::new(c.l.min(r.l), c.t.min(r.t), c.r.max(r.r), c.b.max(r.b)),
        });
    };
    for ls in shapes {
        match &ls.shape {
            Shape::Mark { mark, rect, from, .. } => {
                let far = if *mark == Mark::Arrow { (110.0 * scale) as i32 } else { (24.0 * scale) as i32 + rect.w().max(rect.h()) / 6 };
                let mut r = Rect::new(rect.l - far, rect.t - far, rect.r + far, rect.b + far);
                if let Some((x, y)) = from {
                    r = Rect::new(r.l.min(x - pad), r.t.min(y - pad), r.r.max(x + pad), r.b.max(y + pad));
                }
                add(r);
            }
            Shape::Drawing { scene, k, at } => {
                let edge = 14.0 * scale;
                add(Rect::new(
                    (at.0 - edge) as i32,
                    (at.1 - edge) as i32,
                    (at.0 + scene.size.0 * k + edge) as i32,
                    (at.1 + scene.size.1 * k + edge) as i32,
                ));
            }
            Shape::Box { rect, .. } => add(Rect::new(rect.l - pad, rect.t - pad, rect.r + tag_w, rect.b + pad)),
            Shape::Circle { cx, cy, radius, .. } => {
                let r = (*radius).max(12) + pad;
                add(Rect::new(cx - r, cy - r, cx + r + tag_w, cy + r));
            }
            Shape::Arrow { from, to, .. } => add(Rect::new(
                from.0.min(to.0) - pad,
                from.1.min(to.1) - pad,
                from.0.max(to.0) + tag_w,
                from.1.max(to.1) + pad,
            )),
            Shape::Text { x, y, size_px, text, .. } => {
                let est_w = ((text.chars().count() as f32 * size_px * 0.62 * scale) as i32).clamp((220.0 * scale) as i32, (820.0 * scale) as i32);
                let est_h = ((size_px * 6.5 * scale) as i32).max((120.0 * scale) as i32);
                add(Rect::new(x - est_w / 2 - pad, y - est_h / 2 - pad, x + est_w / 2 + pad, y + est_h / 2 + pad));
            }
            Shape::Callout { anchor, from, .. } => {
                let half_w = (210.0 * scale) as i32;
                let half_h = (56.0 * scale) as i32;
                add(Rect::new(
                    anchor.l.min(from.0 - half_w) - pad,
                    anchor.t.min(from.1 - half_h) - pad,
                    anchor.r.max(from.0 + half_w) + pad,
                    anchor.b.max(from.1 + half_h) + pad,
                ));
            }
            Shape::Workflow { area, .. } => add(*area),
            Shape::Polyline { strokes, .. } => {
                let (mut l, mut t, mut r, mut b) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
                for (pts, _, _) in strokes {
                    for &(px, py) in pts {
                        l = l.min(px);
                        t = t.min(py);
                        r = r.max(px);
                        b = b.max(py);
                    }
                }
                if l <= r && t <= b {
                    add(Rect::new(l - pad, t - pad, r + tag_w, b + pad));
                }
            }
        }
    }
    for rp in ripples {
        add(Rect::new(rp.cx - pad, rp.cy - pad, rp.cx + tag_w, rp.cy + pad));
    }
    b.map(|r| r.intersect(&monitor)).filter(|r| !r.empty())
}

fn pump_messages() {
    let mut msg = MSG::default();
    unsafe {
        while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

/// The longest the overlay sleeps when nothing moves: also how soon it steps aside for a game.
const IDLE_TICK: Duration = Duration::from_millis(250);

fn overlay_thread(monitor: Rect, scale: f32, with_pill: bool, rx: mpsc::Receiver<Cmd>) {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
    }
    let raster = TextRaster::new();
    let mut pill = if with_pill { LayeredWin::create("Clippy Clappy Status") } else { None };
    let mut ann: Option<LayeredWin> = None;
    let mut last_frame = Instant::now();

    let mut mode = StatusMode::Connecting;
    let mut detail = String::new();
    let mut caption = String::new();
    let mut caption_until: Option<Instant> = None;
    let mut level = NO_MIC;
    let mut shapes: Vec<LiveShape> = Vec::new();
    let mut ripples: Vec<Ripple> = Vec::new();
    let mut pill_dirty = true;
    let mut ann_dirty = false;
    let mut stowed_game = false;

    loop {
        pump_messages();
        // 30 fps while something moves; else wake only for a caption that ends or the game
        // check (was every 80 ms, idle or not).
        let now = Instant::now();
        let timeout = if shapes.iter().any(|s| s.moving(now)) {
            // ink: a frame every 16 ms, whatever the last one took to draw
            Duration::from_millis(16).saturating_sub(now.saturating_duration_since(last_frame))
        } else if !ripples.is_empty() || level > 0.02 {
            Duration::from_millis(33)
        } else {
            let to_caption = caption_until.map_or(IDLE_TICK, |u| u.saturating_duration_since(Instant::now()));
            // a drawing that is about to go: wake as it starts to
            let to_go = shapes.iter().map(|s| s.expires.saturating_duration_since(now)).min().unwrap_or(IDLE_TICK);
            let to_go = to_go.saturating_sub(Duration::from_millis(GO_MS as u64)).max(Duration::from_millis(10));
            to_caption.min(to_go).clamp(Duration::from_millis(10), IDLE_TICK)
        };
        let mut quit = false;
        match rx.recv_timeout(timeout) {
            Ok(cmd) => {
                if apply_cmd(cmd, &mut mode, &mut detail, &mut caption, &mut caption_until, &mut level, &mut shapes, &mut ripples, &mut pill_dirty, &mut ann_dirty) {
                    quit = true;
                }
                while let Ok(more) = rx.try_recv() {
                    if apply_cmd(more, &mut mode, &mut detail, &mut caption, &mut caption_until, &mut level, &mut shapes, &mut ripples, &mut pill_dirty, &mut ann_dirty) {
                        quit = true;
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => quit = true,
        }
        if quit {
            break;
        }
        let now = Instant::now();
        if let Some(u) = caption_until
            && now >= u
        {
            caption.clear();
            caption_until = None;
            pill_dirty = true;
        }
        let (bs, br) = (shapes.len(), ripples.len());
        shapes.retain(|s| s.expires > now);
        ripples.retain(|r| now.saturating_duration_since(r.started) < Duration::from_millis(550));
        if shapes.len() != bs || ripples.len() != br || !ripples.is_empty() || shapes.iter().any(|s| s.moving(now)) {
            ann_dirty = true;
        }
        if is_fullscreen_game() {
            if !stowed_game {
                if let Some(p) = pill.as_mut() {
                    p.stow();
                }
                if let Some(a) = ann.as_mut() {
                    a.stow();
                }
                stowed_game = true;
            }
            continue;
        } else if stowed_game {
            stowed_game = false;
            pill_dirty = true;
            ann_dirty = true;
        }

        if pill_dirty {
            pill_dirty = false;
            let shown = pill_text(&mode, &detail, &caption);
            let text_px = raster.as_ref().map_or(400, |r| r.measure_width(&shown, PILL_FONT * scale)) as f32;
            let pw = (pill_width(text_px / scale, level) * scale).round() as i32;
            let ph = (42.0 * scale).round() as i32;
            let px = monitor.l + (monitor.w() - pw) / 2;
            let py = monitor.t + (28.0 * scale).round() as i32;
            if let Some(p) = pill.as_mut()
                && let Some(buf) = p.ensure_buf(pw, ph)
            {
                draw_pill(buf, pw, ph, scale, &mode, &shown, level, raster.as_ref());
                let _ = p.present(px, py);
            }
        }
        if ann_dirty {
            ann_dirty = false;
            last_frame = Instant::now();
            if ann.is_none() && !(shapes.is_empty() && ripples.is_empty()) {
                ann = LayeredWin::create("Clippy Clappy Annotations");
            }
            if let Some(bounds) = union_bounds(&shapes, &ripples, monitor, scale) {
                if let Some(a) = ann.as_mut()
                    && let Some(buf) = a.ensure_buf(bounds.w(), bounds.h())
                {
                    draw_annotations(buf, bounds.w(), bounds.h(), (bounds.l, bounds.t), scale, &shapes, &ripples, now, raster.as_ref());
                    let _ = a.present(bounds.l, bounds.t);
                }
            } else if let Some(a) = ann.as_mut() {
                a.stow();
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_cmd(
    cmd: Cmd,
    mode: &mut StatusMode,
    detail: &mut String,
    caption: &mut String,
    caption_until: &mut Option<Instant>,
    level: &mut f32,
    shapes: &mut Vec<LiveShape>,
    ripples: &mut Vec<Ripple>,
    pill_dirty: &mut bool,
    ann_dirty: &mut bool,
) -> bool {
    match cmd {
        Cmd::Status(m, d) => {
            // A new state ends the last result (a new task started, or a pause).
            if *mode != m || *detail != d {
                caption.clear();
                *caption_until = None;
            }
            *mode = m;
            *detail = d;
            *pill_dirty = true;
        }
        Cmd::Caption(t) => {
            *caption = t.lines().map(str::trim).filter(|l| !l.is_empty()).collect::<Vec<_>>().join(" ");
            *caption_until = (!caption.is_empty()).then(|| Instant::now() + caption_ttl(caption));
            *pill_dirty = true;
        }
        Cmd::AudioLevel(l) => {
            if (l - *level).abs() > 0.03 {
                *level = l;
                *pill_dirty = true;
            }
        }
        Cmd::Annotate(shape, ttl) => {
            let born = Instant::now();
            shapes.push(LiveShape { shape, born, expires: born + ttl });
            if shapes.len() > 12 {
                shapes.remove(0);
            }
            *ann_dirty = true;
        }
        Cmd::ClickRipple(cx, cy, label) => {
            ripples.push(Ripple { cx, cy, label, started: Instant::now() });
            *ann_dirty = true;
        }
        Cmd::Clear => {
            shapes.clear();
            ripples.clear();
            *ann_dirty = true;
        }
        Cmd::Shutdown => return true,
    }
    false
}

pub fn verify_live_window(monitor: Rect, dpi_scale_pct: u32) -> String {
    let ov = ClappyOverlay::start(monitor, dpi_scale_pct);
    ov.handle().set_status(StatusMode::Listening, "Ready");
    std::thread::sleep(Duration::from_millis(220));
    let info = unsafe {
        let cls: Vec<u16> = "ClippyClappyOverlay\0".encode_utf16().collect();
        let tit: Vec<u16> = "Clippy Clappy Status\0".encode_utf16().collect();
        match FindWindowW(PCWSTR(cls.as_ptr()), PCWSTR(tit.as_ptr())) {
            Ok(hwnd) if !hwnd.0.is_null() => {
                let vis = IsWindowVisible(hwnd).as_bool();
                let mut rc = windows::Win32::Foundation::RECT::default();
                let _ = GetWindowRect(hwnd, &mut rc);
                format!(
                    "ok(vis={vis}, rect=[{},{},{}x{}], scale={}pct)",
                    rc.left,
                    rc.top,
                    rc.right - rc.left,
                    rc.bottom - rc.top,
                    dpi_scale_pct
                )
            }
            _ => "ERR(window not found)".into(),
        }
    };
    drop(ov);
    info
}

pub fn render_preview_png(path: &std::path::Path) -> Result<(), String> {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
    }
    let (w, h) = (1280u32, 720u32);
    let mut bg = Image::new(w, h);
    bg.fill(Rect::new(0, 0, w as i32, h as i32), [28, 24, 20]);
    let raster = TextRaster::new();
    let mut overlay_buf = vec![0u8; (w * h * 4) as usize];

    for (m, d, cap, lvl, ox, oy) in [
        (StatusMode::Listening, "Qwen3-VL-8B Astra R3", "", 0.6f32, 20, 18),
        (StatusMode::Acting, "Sketching workflow", "", 0.2f32, 360, 18),
        (StatusMode::Listening, "Qwen3-VL-8B Astra R3", "Drew waving stick figure + workflow", NO_MIC, 20, 662),
    ] {
        let text = pill_text(&m, d, cap);
        let tw = raster.as_ref().map_or(200, |r| r.measure_width(&text, PILL_FONT)) as f32;
        let (pw, ph) = (pill_width(tw, lvl) as i32, 40i32);
        let mut pbuf = vec![0u8; (pw * ph * 4) as usize];
        draw_pill(&mut pbuf, pw, ph, 1.0, &m, &text, lvl, raster.as_ref());
        blend_over(&mut bg.px, w as usize, h as usize, &pbuf, pw as usize, ph as usize, ox, oy);
    }

    let now = Instant::now();
    let done_born = now - Duration::from_secs(2);
    let mut shapes = vec![
        // Floating Skydive screen text banner
        LiveShape {
            born: done_born,
            shape: Shape::Text {
                text: "Skydive Canvas: Live Screen Text & Instant Workflows".into(),
                x: 640,
                y: 110,
                size_px: 26.0,
                rgb: parse_color(Some("cyan")),
                card: true,
            },
            expires: now + Duration::from_secs(10),
        },
        // Numbered Skydive UI callout pointing to a target button
        LiveShape {
            born: done_born,
            shape: Shape::Callout {
                anchor: Rect::new(980, 180, 1180, 232),
                from: (820, 210),
                text: "Click Export PDF".into(),
                number: Some(1),
                rgb: parse_color(Some("green")),
            },
            expires: now + Duration::from_secs(10),
        },
        // 4-step animated Workflow diagram
        LiveShape {
            born: done_born,
            shape: Shape::Workflow {
                title: "Workflow: Checkout -> Receipt".into(),
                steps: vec![
                    "Open Cart".into(),
                    "Apply Promo Code".into(),
                    "Verify Shipping".into(),
                    "Confirm Order".into(),
                ],
                area: Rect::new(60, 410, 1220, 640),
                rgb: parse_color(Some("cyan")),
            },
            expires: now + Duration::from_secs(10),
        },
    ];
    // Hand-drawn animated vector stick figures (standing, waving, celebrating!)
    for (idx, pose) in ["stick figure", "waving stick figure", "celebrating stick figure"].into_iter().enumerate() {
        if let Ok(sc) = crate::draw::scene(pose) {
            let cell = Rect::new(60 + idx as i32 * 210, 180, 240 + idx as i32 * 210, 380);
            let (k, at) = sc.fit(cell, 0.85);
            shapes.push(LiveShape {
                born: done_born,
                shape: Shape::Drawing { scene: Arc::new(sc), k, at },
                expires: now + Duration::from_secs(10),
            });
        }
    }
    let ripples = vec![Ripple {
        cx: 1080,
        cy: 206,
        label: "Target".into(),
        started: now - Duration::from_millis(140),
    }];
    draw_annotations(&mut overlay_buf, w as i32, h as i32, (0, 0), 1.0, &shapes, &ripples, now, raster.as_ref());
    blend_over(&mut bg.px, w as usize, h as usize, &overlay_buf, w as usize, h as usize, 0, 0);

    let enc = WicEncoder::new()?;
    let png = enc.encode_png(&bg)?;
    std::fs::write(path, png).map_err(|e| format!("{}: {e}", path.display()))
}

#[allow(clippy::too_many_arguments)]
fn blend_over(dst: &mut [u8], dw: usize, dh: usize, src: &[u8], sw: usize, sh: usize, ox: i32, oy: i32) {
    for y in 0..sh {
        let dy = oy + y as i32;
        if dy < 0 || dy as usize >= dh {
            continue;
        }
        for x in 0..sw {
            let dx = ox + x as i32;
            if dx < 0 || dx as usize >= dw {
                continue;
            }
            let si = (y * sw + x) * 4;
            let sa = u32::from(src[si + 3]);
            if sa == 0 {
                continue;
            }
            let di = (dy as usize * dw + dx as usize) * 4;
            let inv = 255 - sa;
            for c in 0..4 {
                dst[di + c] = (u32::from(src[si + c]) + (u32::from(dst[di + c]) * inv + 127) / 255).min(255) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pill_shows_the_last_result_then_the_state() {
        let ready = StatusMode::Listening;
        // The result was hidden behind the model's name before: detail always won.
        assert_eq!(pill_text(&ready, "GUI-Owl", "Opened Notepad"), "Opened Notepad");
        assert_eq!(pill_text(&ready, "GUI-Owl", ""), "Ready · GUI-Owl");
        assert_eq!(pill_text(&StatusMode::Paused, "", ""), "Paused");
        assert_eq!(pill_width(20.0, NO_MIC), PILL_MIN_W);
        assert_eq!(pill_width(2_000.0, 0.5), PILL_MAX_W);
        assert!(pill_width(200.0, NO_MIC) < pill_width(200.0, 0.0), "no bars, no room for them");
        assert_eq!(caption_ttl("Opened Notepad"), Duration::from_millis(3_000));
        assert!(caption_ttl(&"word ".repeat(40)) > Duration::from_secs(10));
    }

    #[test]
    fn a_new_state_ends_the_last_result() {
        let (mut mode, mut detail, mut caption) = (StatusMode::Listening, "m".to_string(), String::new());
        let (mut until, mut level, mut shapes, mut ripples) = (None, 0.0, Vec::new(), Vec::new());
        let (mut pd, mut ad) = (false, false);
        let mut apply = |cmd: Cmd, mode: &mut StatusMode, detail: &mut String, caption: &mut String| {
            apply_cmd(cmd, mode, detail, caption, &mut until, &mut level, &mut shapes, &mut ripples, &mut pd, &mut ad)
        };
        apply(Cmd::Caption("Opened\nNotepad".into()), &mut mode, &mut detail, &mut caption);
        assert_eq!(caption, "Opened Notepad");
        apply(Cmd::Status(StatusMode::Listening, "m".into()), &mut mode, &mut detail, &mut caption);
        assert_eq!(caption, "Opened Notepad", "the same state again keeps it");
        apply(Cmd::Status(StatusMode::Acting, "Click".into()), &mut mode, &mut detail, &mut caption);
        assert!(caption.is_empty());
    }

    #[test]
    fn preview_renders_valid_png() {
        let p = std::env::temp_dir().join("clippy-clappy-overlay-test.png");
        render_preview_png(&p).unwrap();
        let b = std::fs::read(&p).unwrap();
        assert!(b.len() > 2000);
        assert_eq!(&b[..8], b"\x89PNG\r\n\x1a\n");
        let _ = std::fs::remove_file(&p);
    }
}

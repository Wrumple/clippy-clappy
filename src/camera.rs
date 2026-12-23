//! The camera view: a window showing the webcam, mirrored like a mirror, with things drawn on
//! it that follow the person (a name over the head, a box around the face, the calls of a
//! rock paper scissors round). Frames stay in this process; the only place one goes is the
//! model the user already runs, when a command asks what the camera shows.

use crate::capture::{Image, WicEncoder, downscale_fast, fit};
use crate::providers::TurnFrame;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use windows::Graphics::Imaging::{BitmapBufferAccessMode, BitmapPixelFormat, SoftwareBitmap};
use windows::Media::Capture::Frames::{MediaFrameReader, MediaFrameSource, MediaFrameSourceKind};
use windows::Media::Capture::{
    MediaCapture, MediaCaptureInitializationSettings, MediaCaptureMemoryPreference,
    StreamingCaptureMode,
};
use windows::Media::FaceAnalysis::FaceDetector;
use windows::Media::MediaProperties::MediaEncodingSubtypes;
use windows::Storage::Streams::DataWriter;
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::System::WinRT::IMemoryBufferByteAccess;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{HSTRING, Interface, w};

/// A face in frame pixels, as shown (already mirrored).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FaceBox {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

#[derive(Clone, Debug, Default)]
struct Overlay {
    /// Text that rides above the head.
    label: Option<String>,
    face_box: bool,
    /// Big lines across the top (a countdown, a result). First line is the largest.
    banner: Vec<String>,
}

struct Shared {
    frame: Mutex<Option<Arc<Image>>>,
    frames: AtomicU64,
    face_checks: AtomicU64,
    face_hits: AtomicU64,
    /// The largest face, smoothed, and when it was last seen.
    face: Mutex<Option<(FaceBox, Instant)>>,
    overlay: Mutex<Overlay>,
    stop: AtomicBool,
    hwnd: AtomicIsize,
    error: Mutex<Option<String>>,
}

static VIEW: Mutex<Option<Arc<Shared>>> = Mutex::new(None);
/// A rock paper scissors round was played in this run ("again" then means another one).
static PLAYED: AtomicBool = AtomicBool::new(false);
/// The last planned activity and the words that asked for it.
static LAST_PLAN: Mutex<Option<(String, Plan)>> = Mutex::new(None);

fn view() -> Option<Arc<Shared>> {
    VIEW.lock().unwrap_or_else(|p| p.into_inner()).clone().filter(|v| !v.stop.load(Ordering::Acquire))
}

pub fn is_open() -> bool {
    view().is_some()
}

/// What a sentence asks of the camera view.
#[derive(Clone, Debug, PartialEq)]
pub enum Cmd {
    Show,
    Hide,
    /// `None` = the user's own name.
    Label(Option<String>),
    Unlabel,
    FaceBox(bool),
    /// Rock paper scissors, played until one side has this many wins.
    Play { wins: u32 },
    /// Any other game or thing to watch for, in the user's words.
    Activity(String),
    /// Remember what to call the user.
    SetName(String),
    /// A question about what the camera shows.
    Ask(String),
}

fn clean_label(text: &str) -> Option<String> {
    let mut t = text.trim().trim_end_matches(['.', '!', '?']).trim();
    for intro in ["the name ", "the words ", "the word ", "the text ", "the label ", "a label saying ", "a sign saying "] {
        if t.len() > intro.len() && t.get(..intro.len()).is_some_and(|s| s.eq_ignore_ascii_case(intro)) {
            t = &t[intro.len()..];
        }
    }
    let t = t.trim().trim_matches(['"', '\'', '\u{201c}', '\u{201d}']).trim();
    (!t.is_empty() && t.chars().count() <= 40).then(|| t.to_string())
}

/// Read a camera command. `None` for anything else.
pub fn parse(prompt: &str) -> Option<Cmd> {
    let clean = crate::reflex::strip_conversational_wrappers(prompt);
    let text = clean.trim().trim_end_matches(['.', '!', '?']).trim();
    let low = text.to_ascii_lowercase();
    if low.is_empty() || low.len() > 160 {
        return None;
    }
    let has = |words: &[&str]| words.iter().any(|w| low.contains(w));

    // Plain rock paper scissors has its own tested table; a variant ("... lizard spock") is
    // planned like any other game.
    if (has(&["rock paper scissors", "rock, paper, scissors", "rock-paper-scissors", "roshambo"]) || low == "rps")
        && !has(&["lizard", "spock", "well", "fire", "water", "dynamite"])
    {
        let wins = if has(&["best of 5", "best of five", "first to 3", "first to three"]) {
            3
        } else if has(&["best of 3", "best of three", "first to 2", "first to two"]) {
            2
        } else {
            1
        };
        return Some(Cmd::Play { wins });
    }
    if is_open()
        && matches!(
            low.as_str(),
            "again" | "play again" | "one more" | "one more time" | "rematch" | "another round"
                | "go again" | "another one" | "lets go again" | "let's go again"
        )
    {
        // Whatever was played last, once more.
        if let Some((request, _)) = LAST_PLAN.lock().unwrap_or_else(|p| p.into_inner()).clone() {
            return Some(Cmd::Activity(request));
        }
        if PLAYED.load(Ordering::Acquire) {
            return Some(Cmd::Play { wins: 1 });
        }
    }

    // Any other game or thing to watch for: the model plans it (see `Plan`).
    let media = has(&[
        "music", "song", "video", "spotify", "youtube", "playlist", "album", "movie", "netflix",
        "radio", "podcast", "track", "episode", "stream",
    ]);
    let game_intro = [
        "let's play ", "lets play ", "let us play ", "wanna play ", "want to play ", "i want to play ",
        "can we play ", "how about a game of ", "a game of ", "let's do ", "lets do ",
    ]
    .iter()
    .any(|p| low.starts_with(p));
    let play_with_me = low.starts_with("play ")
        && (has(&[" with me", " on camera", " over camera", " over the camera", " on the camera", " against me"]) || is_open());
    let watch_intro = [
        "tell me when i ", "tell me when i'm ", "let me know when i ", "tell me every time i ",
        "count how many times i ", "count my ", "count every time i ", "watch me and ",
        "keep telling me ", "every time i ", "tell me if i ",
    ]
    .iter()
    .any(|p| low.starts_with(p))
        || (low.starts_with("say ") && has(&[" when i ", " every time i ", " whenever i "]));
    if !media && (game_intro || play_with_me || watch_intro) {
        return Some(Cmd::Activity(text.to_string()));
    }

    const SHOW: &[&str] = &[
        "show the camera", "show me the camera", "show camera", "camera view", "open the camera view",
        "open camera view", "start the camera", "start the camera view", "start camera view",
        "turn on the camera", "turn the camera on", "turn on my camera", "camera on",
        "show me on camera", "show my camera", "show my webcam", "show the webcam",
        "put me on camera", "can you see me", "see me", "look at me", "show me myself",
    ];
    if SHOW.contains(&low.as_str()) {
        return Some(Cmd::Show);
    }
    const HIDE: &[&str] = &[
        "close the camera", "close the camera view", "close camera view", "camera off",
        "turn off the camera", "turn the camera off", "turn off my camera", "stop the camera",
        "hide the camera", "stop camera", "close camera", "stop looking at me",
    ];
    if is_open() && HIDE.contains(&low.as_str()) {
        return Some(Cmd::Hide);
    }

    let on_me = has(&[" my head", " over me", " above me", " on me", " my face", " my forehead"]);
    let over = has(&[" over ", " above ", " on top of ", " on my ", " on me"]);
    if has(&["remove", "clear", "take off", "take away", "hide", "delete", "get rid of", "turn off"])
        && has(&["name", "label", "tag", "annotation", "box"])
        && is_open()
    {
        return Some(if has(&["box"]) { Cmd::FaceBox(false) } else { Cmd::Unlabel });
    }
    if has(&["box around", "outline my face", "track my face", "frame my face", "square around"])
        && has(&[" my face", " my head", " me"])
    {
        return Some(Cmd::FaceBox(true));
    }
    if (has(&["my name"]) && on_me && over) || has(&["name tag on me", "name tag over", "name tag above"]) || low == "label me" {
        return Some(Cmd::Label(None));
    }
    for intro in ["my name is ", "call me ", "my name's "] {
        if low.starts_with(intro) {
            return clean_label(&text[intro.len()..]).map(Cmd::SetName);
        }
    }
    for intro in ["label me as ", "label me ", "tag me as ", "tag me "] {
        if low.starts_with(intro) {
            return clean_label(&text[intro.len()..]).map(|t| Cmd::Label(Some(t)));
        }
    }
    // "put <text> over my head"
    if on_me
        && over
        && let Some(i) = ["put ", "place ", "write ", "show ", "add ", "display ", "draw ", "stick ", "float "]
            .iter()
            .find_map(|v| low.starts_with(v).then_some(v.len()))
    {
        let body = &text[i..];
        let body_low = &low[i..];
        let cut = [" over ", " above ", " on top of ", " on my ", " on me"]
            .iter()
            .filter_map(|j| body_low.rfind(j))
            .min()?;
        return clean_label(&body[..cut]).map(|t| Cmd::Label(Some(t)));
    }

    const ASKS: &[&str] = &[
        "what am i holding", "what am i wearing", "how many fingers", "what do you see on camera",
        "what do you see on the camera", "what's on camera", "what is on camera",
        "what can you see on camera", "what color is my shirt", "what colour is my shirt",
        "am i smiling", "describe me", "what do i look like", "do you see me",
        "who is on camera", "what is behind me", "what's behind me", "how do i look",
        "what am i showing", "what is in my hand", "what's in my hand",
    ];
    let question = ["what", "who", "how", "is ", "am ", "do ", "does", "can ", "describe", "tell", "read", "which", "are "]
        .iter()
        .any(|q| low.starts_with(q));
    if ASKS.iter().any(|a| low.starts_with(a))
        || (question && has(&["on camera", "on the camera", "in the camera", "through the camera", "to the camera", "webcam", "at the camera"]))
    {
        return Some(Cmd::Ask(text.to_string()));
    }
    None
}

fn name_file() -> Option<std::path::PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA")?;
    Some(std::path::PathBuf::from(base).join("ClippyClappy").join("name.txt"))
}

pub fn save_name(name: &str) -> Result<(), String> {
    let path = name_file().ok_or("no place to keep the name")?;
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    std::fs::write(&path, name.trim()).map_err(|e| format!("could not save the name: {e}"))
}

/// What to call the user: the name they gave, else the one on their Windows account.
pub fn user_name() -> String {
    if let Some(saved) = name_file().and_then(|p| std::fs::read_to_string(p).ok())
        && !saved.trim().is_empty()
    {
        return saved.trim().chars().take(40).collect();
    }
    use windows::Win32::Security::Authentication::Identity::{GetUserNameExW, NameDisplay};
    let mut buf = [0u16; 256];
    let mut len = buf.len() as u32;
    let ok = unsafe { GetUserNameExW(NameDisplay, Some(windows::core::PWSTR(buf.as_mut_ptr())), &mut len) };
    let display = if ok { String::from_utf16_lossy(&buf[..len as usize]) } else { String::new() };
    if !display.trim().is_empty() {
        return display.trim().to_string();
    }
    std::env::var("USERNAME").unwrap_or_else(|_| "Me".into())
}

// ---------------------------------------------------------------------------------------
// Frames

fn err(what: &str, e: windows::core::Error) -> String {
    let msg = e.message();
    if msg.trim().is_empty() { format!("{what} ({:#x})", e.code().0) } else { format!("{what}: {}", msg.trim()) }
}

struct Camera {
    capture: MediaCapture,
    reader: MediaFrameReader,
}

impl Camera {
    fn open() -> Result<Self, String> {
        let settings = MediaCaptureInitializationSettings::new().map_err(|e| err("camera", e))?;
        let _ = settings.SetStreamingCaptureMode(StreamingCaptureMode::Video);
        let _ = settings.SetMemoryPreference(MediaCaptureMemoryPreference::Cpu);
        let capture = MediaCapture::new().map_err(|e| err("camera", e))?;
        capture
            .InitializeWithSettingsAsync(&settings)
            .and_then(|op| op.join())
            .map_err(|e| err("No camera could be opened", e))?;
        let mut color: Option<MediaFrameSource> = None;
        for pair in capture.FrameSources().map_err(|e| err("camera", e))? {
            let Ok(source) = pair.Value() else { continue };
            if source.Info().and_then(|i| i.SourceKind()).ok() == Some(MediaFrameSourceKind::Color) {
                color = Some(source);
                break;
            }
        }
        let source = color.ok_or("The camera has no colour picture")?;
        // 1280x720 at 24 fps or more when the camera offers it: sharp enough for a face
        // across the room, light enough to mirror and draw 30 times a second.
        // `CLIPPY_CAMERA_WIDTH` asks for another size (640 for a slow PC, 1920 for detail).
        let want_w: i64 = std::env::var("CLIPPY_CAMERA_WIDTH").ok().and_then(|s| s.parse().ok()).unwrap_or(1280);
        if let Ok(formats) = source.SupportedFormats() {
            let mut best: Option<(i64, windows::Media::Capture::Frames::MediaFrameFormat)> = None;
            for f in formats {
                let Ok(v) = f.VideoFormat() else { continue };
                let (w, h) = (v.Width().unwrap_or(0) as i64, v.Height().unwrap_or(0) as i64);
                let fps = f
                    .FrameRate()
                    .ok()
                    .and_then(|r| Some(r.Numerator().ok()? as f64 / r.Denominator().ok()?.max(1) as f64))
                    .unwrap_or(0.0);
                if std::env::var_os("CLIPPY_CAMERA_DEBUG").is_some() {
                    eprintln!("[camera] offers {w}x{h} {fps:.0} fps {}", f.Subtype().map(|s| s.to_string()).unwrap_or_default());
                }
                if w == 0 || fps < 23.0 {
                    continue;
                }
                let score = (w - want_w).abs() + (h - want_w * 9 / 16).abs();
                if best.as_ref().is_none_or(|(s, _)| score < *s) {
                    best = Some((score, f));
                }
            }
            if let Some((_, f)) = best {
                let _ = source.SetFormatAsync(&f).and_then(|op| op.join());
            }
        }
        let subtype = MediaEncodingSubtypes::Bgra8().map_err(|e| err("camera", e))?;
        let reader = capture
            .CreateFrameReaderWithSubtypeAsync(&source, &subtype)
            .and_then(|op| op.join())
            .map_err(|e| err("The camera could not be read", e))?;
        reader
            .StartAsync()
            .and_then(|op| op.join())
            .map_err(|e| err("The camera is in use by another app", e))?;
        Ok(Self { capture, reader })
    }

    /// The newest frame, mirrored, or `None` when there is no new one yet.
    fn next(&self) -> Option<Image> {
        let frame = self.reader.TryAcquireLatestFrame().ok()?;
        let bitmap = frame.VideoMediaFrame().ok()?.SoftwareBitmap().ok()?;
        let out = mirrored(&bitmap);
        let _ = bitmap.Close();
        let _ = frame.Close();
        out
    }
}

impl Drop for Camera {
    fn drop(&mut self) {
        let _ = self.reader.StopAsync().and_then(|op| op.join());
        let _ = self.reader.Close();
        let _ = self.capture.Close();
    }
}

fn mirrored(bitmap: &SoftwareBitmap) -> Option<Image> {
    let buffer = bitmap.LockBuffer(BitmapBufferAccessMode::Read).ok()?;
    let plane = buffer.GetPlaneDescription(0).ok()?;
    let (w, h, stride) = (plane.Width as usize, plane.Height as usize, plane.Stride as usize);
    let reference = buffer.CreateReference().ok()?;
    let mut out = None;
    unsafe {
        let access: IMemoryBufferByteAccess = reference.cast().ok()?;
        let mut data = std::ptr::null_mut::<u8>();
        let mut len = 0u32;
        if access.GetBuffer(&mut data, &mut len).is_ok()
            && !data.is_null()
            && w > 0
            && h > 0
            && plane.StartIndex as usize + (h - 1) * stride + w * 4 <= len as usize
        {
            let src = std::slice::from_raw_parts(data.add(plane.StartIndex as usize), len as usize - plane.StartIndex as usize);
            let mut img = Image::new(w as u32, h as u32);
            for y in 0..h {
                let row = &src[y * stride..y * stride + w * 4];
                let dst = &mut img.px[y * w * 4..(y + 1) * w * 4];
                for x in 0..w {
                    let s = (w - 1 - x) * 4;
                    dst[x * 4] = row[s];
                    dst[x * 4 + 1] = row[s + 1];
                    dst[x * 4 + 2] = row[s + 2];
                    dst[x * 4 + 3] = 255;
                }
            }
            out = Some(img);
        }
    }
    let _ = reference.Close();
    let _ = buffer.Close();
    out
}

/// A picture file standing in for the camera (`CLIPPY_CAMERA_FILE`), for tests: shown as is.
pub fn load_picture(path: &str) -> Result<Image, String> {
    use windows::Win32::Foundation::GENERIC_READ;
    use windows::Win32::Graphics::Imaging::*;
    use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
    unsafe {
        let factory: IWICImagingFactory = CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)
            .map_err(|e| err("picture", e))?;
        let decoder = factory
            .CreateDecoderFromFilename(&HSTRING::from(path), None, GENERIC_READ, WICDecodeMetadataCacheOnDemand)
            .map_err(|e| err("picture could not be opened", e))?;
        let frame = decoder.GetFrame(0).map_err(|e| err("picture", e))?;
        let bgra = WICConvertBitmapSource(&GUID_WICPixelFormat32bppBGRA, &frame).map_err(|e| err("picture", e))?;
        let (mut w, mut h) = (0u32, 0u32);
        bgra.GetSize(&mut w, &mut h).map_err(|e| err("picture", e))?;
        let mut img = Image::new(w, h);
        bgra.CopyPixels(std::ptr::null(), w * 4, &mut img.px).map_err(|e| err("picture", e))?;
        for px in img.px.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        Ok(img)
    }
}

/// The largest face in the picture, in its pixels.
fn largest_face(detector: &FaceDetector, img: &Image) -> Option<FaceBox> {
    let (dw, dh) = fit(img.w, img.h, 480);
    let small = downscale_fast(img, dw, dh);
    let gray: Vec<u8> = small
        .px
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| ((u32::from(p[2]) * 77 + u32::from(p[1]) * 150 + u32::from(p[0]) * 29) >> 8) as u8)
        .collect();
    let writer = DataWriter::new().ok()?;
    writer.WriteBytes(&gray).ok()?;
    let buffer = writer.DetachBuffer().ok()?;
    let bitmap = SoftwareBitmap::CreateCopyFromBuffer(&buffer, BitmapPixelFormat::Gray8, small.w as i32, small.h as i32).ok()?;
    let faces = detector.DetectFacesAsync(&bitmap).ok()?.join().ok()?;
    let _ = bitmap.Close();
    let (sx, sy) = (img.w as f32 / small.w as f32, img.h as f32 / small.h as f32);
    faces
        .into_iter()
        .filter_map(|f| f.FaceBox().ok())
        .max_by_key(|b| b.Width * b.Height)
        .map(|b| FaceBox { x: b.X as f32 * sx, y: b.Y as f32 * sy, w: b.Width as f32 * sx, h: b.Height as f32 * sy })
}

fn capture_loop(shared: Arc<Shared>, ready: std::sync::mpsc::Sender<Result<(u32, u32), String>>) {
    let _com = crate::capture::ComMtaGuard::enter();
    let still = std::env::var("CLIPPY_CAMERA_FILE").ok().filter(|p| !p.is_empty());
    let source: Result<(Option<Camera>, Option<Arc<Image>>), String> = match &still {
        Some(path) => load_picture(path).map(|img| (None, Some(Arc::new(img)))),
        None => Camera::open().map(|c| (Some(c), None)),
    };
    let (camera, picture) = match source {
        Ok(s) => s,
        Err(why) => {
            let _ = ready.send(Err(why));
            return;
        }
    };
    let mut announced = false;
    let started = Instant::now();
    while !shared.stop.load(Ordering::Acquire) {
        let fresh: Option<Arc<Image>> = match (&camera, &picture) {
            (Some(cam), _) => cam.next().map(Arc::new),
            (None, Some(pic)) => {
                std::thread::sleep(Duration::from_millis(33));
                Some(pic.clone())
            }
            _ => None,
        };
        let Some(img) = fresh else {
            if !announced && started.elapsed() > Duration::from_secs(6) {
                let _ = ready.send(Err("The camera gave no picture".into()));
                return;
            }
            std::thread::sleep(Duration::from_millis(4));
            continue;
        };
        if !announced {
            announced = true;
            eprintln!("[camera] {}x{}", img.w, img.h);
            let _ = ready.send(Ok((img.w, img.h)));
        }
        *shared.frame.lock().unwrap_or_else(|p| p.into_inner()) = Some(img.clone());
        shared.frames.fetch_add(1, Ordering::AcqRel);
    }
    let secs = started.elapsed().as_secs_f32().max(0.001);
    let brightness = shared.frame.lock().unwrap_or_else(|p| p.into_inner()).as_ref().map_or(0, |img| {
        let sum: u64 = img.px.as_chunks::<4>().0.iter().step_by(97).map(|p| (u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2])) / 3).sum();
        sum / (img.px.len() as u64 / 4 / 97).max(1)
    });
    eprintln!(
        "[camera] closed: {:.0} frames a second, brightness {brightness} of 255, a face in {} of {} checks",
        shared.frames.load(Ordering::Acquire) as f32 / secs,
        shared.face_hits.load(Ordering::Acquire),
        shared.face_checks.load(Ordering::Acquire),
    );
}

/// Finds the face on its own thread: a check takes longer than a frame, and the picture
/// must not wait for it.
fn face_loop(shared: Arc<Shared>) {
    let _com = crate::capture::ComMtaGuard::enter();
    let Ok(detector) = FaceDetector::CreateAsync().and_then(|op| op.join()) else { return };
    let mut seen_frame = 0u64;
    while !shared.stop.load(Ordering::Acquire) {
        let now = shared.frames.load(Ordering::Acquire);
        let img = shared.frame.lock().unwrap_or_else(|p| p.into_inner()).clone();
        let Some(img) = img.filter(|_| now != seen_frame) else {
            std::thread::sleep(Duration::from_millis(5));
            continue;
        };
        seen_frame = now;
        let found = largest_face(&detector, &img);
        let mut face = shared.face.lock().unwrap_or_else(|p| p.into_inner());
        match (found, *face) {
            (Some(new), Some((old, _))) => {
                // Half way to the new place each time: steady, and never far behind.
                let mix = |a: f32, b: f32| a + (b - a) * 0.5;
                let smooth = FaceBox { x: mix(old.x, new.x), y: mix(old.y, new.y), w: mix(old.w, new.w), h: mix(old.h, new.h) };
                *face = Some((smooth, Instant::now()));
            }
            (Some(new), None) => *face = Some((new, Instant::now())),
            (None, Some((_, seen))) if seen.elapsed() > Duration::from_millis(700) => *face = None,
            _ => {}
        }
        shared.face_checks.fetch_add(1, Ordering::AcqRel);
        if face.is_some() {
            shared.face_hits.fetch_add(1, Ordering::AcqRel);
        }
    }
}

// ---------------------------------------------------------------------------------------
// The window

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

/// White text with a dark edge, centred on `cx`, its bottom at `bottom`. Returns its height.
unsafe fn outlined_text(dc: HDC, text: &str, cx: i32, bottom: i32, height: i32) {
    unsafe {
        let font = CreateFontW(
            -height, 0, 0, 0, 700, 0, 0, 0,
            DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
            0, w!("Segoe UI"),
        );
        let old_font = SelectObject(dc, font.into());
        let chars = wide(text);
        let mut size = windows::Win32::Foundation::SIZE::default();
        let _ = GetTextExtentPoint32W(dc, &chars, &mut size);
        let (x, y) = (cx - size.cx / 2, bottom - size.cy);
        SetBkMode(dc, TRANSPARENT);
        // A dark edge first (a pen straddles the outline, so it is drawn under the letters),
        // then the letters in white on top.
        let pen = CreatePen(PS_SOLID, (height / 6).max(4), windows::Win32::Foundation::COLORREF(0x00181818));
        let old_pen = SelectObject(dc, pen.into());
        let _ = BeginPath(dc);
        let _ = TextOutW(dc, x, y, &chars);
        let _ = EndPath(dc);
        let _ = StrokePath(dc);
        SetTextColor(dc, windows::Win32::Foundation::COLORREF(0x00FFFFFF));
        let _ = TextOutW(dc, x, y, &chars);
        SelectObject(dc, old_pen);
        SelectObject(dc, old_font);
        let _ = DeleteObject(pen.into());
        let _ = DeleteObject(font.into());
    }
}

unsafe fn paint(hwnd: HWND, shared: &Shared) {
    unsafe {
        let mut ps = PAINTSTRUCT::default();
        let screen = BeginPaint(hwnd, &mut ps);
        let mut rc = RECT::default();
        let _ = GetClientRect(hwnd, &mut rc);
        let (cw, ch) = ((rc.right - rc.left).max(1), (rc.bottom - rc.top).max(1));
        let dc = CreateCompatibleDC(Some(screen));
        let canvas = CreateCompatibleBitmap(screen, cw, ch);
        let old = SelectObject(dc, canvas.into());
        FillRect(dc, &rc, HBRUSH(GetStockObject(BLACK_BRUSH).0));

        let frame = shared.frame.lock().unwrap_or_else(|p| p.into_inner()).clone();
        if let Some(img) = frame {
            let (iw, ih) = (img.w as i32, img.h as i32);
            let scale = (cw as f32 / iw as f32).min(ch as f32 / ih as f32);
            let (dw, dh) = ((iw as f32 * scale) as i32, (ih as f32 * scale) as i32);
            let (ox, oy) = ((cw - dw) / 2, (ch - dh) / 2);
            let info = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: iw,
                    biHeight: -ih,
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            SetStretchBltMode(dc, HALFTONE);
            StretchDIBits(dc, ox, oy, dw, dh, 0, 0, iw, ih, Some(img.px.as_ptr().cast()), &info, DIB_RGB_COLORS, SRCCOPY);

            let overlay = shared.overlay.lock().unwrap_or_else(|p| p.into_inner()).clone();
            let face = shared.face.lock().unwrap_or_else(|p| p.into_inner()).map(|(f, _)| f);
            if let Some(f) = face {
                let (fx, fy) = (ox as f32 + f.x * scale, oy as f32 + f.y * scale);
                let (fw, fh) = (f.w * scale, f.h * scale);
                if overlay.face_box {
                    let pen = CreatePen(PS_SOLID, ((fh / 40.0) as i32).max(3), windows::Win32::Foundation::COLORREF(0x0000D0FF));
                    let old_pen = SelectObject(dc, pen.into());
                    let old_brush = SelectObject(dc, GetStockObject(NULL_BRUSH));
                    let _ = Rectangle(dc, fx as i32, fy as i32, (fx + fw) as i32, (fy + fh) as i32);
                    SelectObject(dc, old_pen);
                    SelectObject(dc, old_brush);
                    let _ = DeleteObject(pen.into());
                }
                if let Some(label) = &overlay.label {
                    // The detector's box runs from the brow to the chin: the top of the head
                    // is about a third of its height above it.
                    let height = ((fh * 0.30) as i32).clamp(26, ch / 6);
                    let bottom = ((fy - fh * 0.38) as i32).max(height + 4);
                    outlined_text(dc, label, (fx + fw / 2.0) as i32, bottom, height);
                }
            }
            // Stacked up from the bottom edge, clear of the face.
            let size = |i: usize| if i == 0 { dh / 8 } else { dh / 14 };
            let total: i32 = (0..overlay.banner.len()).map(|i| size(i) + size(i) / 4).sum();
            let mut bottom = oy + dh - dh / 30 - total;
            for (i, line) in overlay.banner.iter().enumerate() {
                bottom += size(i) + size(i) / 4;
                outlined_text(dc, line, cw / 2, bottom, size(i));
            }
        }
        let _ = BitBlt(screen, 0, 0, cw, ch, Some(dc), 0, 0, SRCCOPY);
        SelectObject(dc, old);
        let _ = DeleteObject(canvas.into());
        let _ = DeleteDC(dc);
        let _ = EndPaint(hwnd, &ps);
    }
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    let shared = VIEW.lock().unwrap_or_else(|p| p.into_inner()).clone();
    unsafe {
        match msg {
            WM_PAINT => {
                match &shared {
                    Some(s) => paint(hwnd, s),
                    None => {
                        let mut ps = PAINTSTRUCT::default();
                        BeginPaint(hwnd, &mut ps);
                        let _ = EndPaint(hwnd, &ps);
                    }
                }
                LRESULT(0)
            }
            WM_ERASEBKGND => LRESULT(1),
            WM_TIMER => {
                let _ = InvalidateRect(Some(hwnd), None, false);
                LRESULT(0)
            }
            WM_DESTROY => {
                if let Some(s) = &shared {
                    s.stop.store(true, Ordering::Release);
                }
                PostQuitMessage(0);
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wp, lp),
        }
    }
}

fn window_loop(shared: Arc<Shared>, frame_w: u32, frame_h: u32) {
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::System::Power::{ES_CONTINUOUS, ES_DISPLAY_REQUIRED, ES_SYSTEM_REQUIRED, SetThreadExecutionState};
    unsafe {
        let instance = GetModuleHandleW(None).unwrap_or_default();
        let class = w!("ClippyClappyCamera");
        let wc = WNDCLASSW {
            lpfnWndProc: Some(wndproc),
            hInstance: instance.into(),
            lpszClassName: class,
            hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
            ..Default::default()
        };
        RegisterClassW(&wc);
        // Half the screen wide, in the shape of the picture.
        let screen_w = GetSystemMetrics(SM_CXSCREEN).max(800);
        let screen_h = GetSystemMetrics(SM_CYSCREEN).max(600);
        let mut cw = (screen_w / 2).clamp(640, 1920);
        let mut ch = (cw as i64 * frame_h as i64 / frame_w.max(1) as i64) as i32;
        if ch > screen_h * 8 / 10 {
            ch = screen_h * 8 / 10;
            cw = (ch as i64 * frame_w as i64 / frame_h.max(1) as i64) as i32;
        }
        let mut rc = RECT { left: 0, top: 0, right: cw, bottom: ch };
        let style = WS_OVERLAPPEDWINDOW;
        let _ = AdjustWindowRectEx(&mut rc, style, false, WINDOW_EX_STYLE(0));
        let (ww, wh) = (rc.right - rc.left, rc.bottom - rc.top);
        let Ok(hwnd) = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            class,
            w!("Camera"),
            style,
            (screen_w - ww) / 2,
            (screen_h - wh) / 3,
            ww,
            wh,
            None,
            None,
            Some(instance.into()),
            None,
        ) else {
            shared.stop.store(true, Ordering::Release);
            return;
        };
        shared.hwnd.store(hwnd.0 as isize, Ordering::Release);
        let _ = ShowWindow(hwnd, SW_SHOWNORMAL);
        SetTimer(Some(hwnd), 1, 33, None);
        // A camera view is watched, not typed at: the screen stays on while it is open.
        SetThreadExecutionState(ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED);
        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            if shared.stop.load(Ordering::Acquire) && msg.message != WM_QUIT {
                let _ = DestroyWindow(hwnd);
            }
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        SetThreadExecutionState(ES_CONTINUOUS);
        let _ = UnregisterClassW(class, Some(instance.into()));
    }
    shared.stop.store(true, Ordering::Release);
    shared.hwnd.store(0, Ordering::Release);
}

// ---------------------------------------------------------------------------------------
// What the rest of the program calls

/// Open the camera view (or bring the open one to the front).
pub fn open() -> Result<(), String> {
    if let Some(v) = view() {
        let h = v.hwnd.load(Ordering::Acquire);
        if h != 0 {
            crate::ground::bring_to_front(HWND(h as *mut _));
        }
        return Ok(());
    }
    let shared = Arc::new(Shared {
        frame: Mutex::new(None),
        frames: AtomicU64::new(0),
        face_checks: AtomicU64::new(0),
        face_hits: AtomicU64::new(0),
        face: Mutex::new(None),
        overlay: Mutex::new(Overlay::default()),
        stop: AtomicBool::new(false),
        hwnd: AtomicIsize::new(0),
        error: Mutex::new(None),
    });
    let (tx, rx) = std::sync::mpsc::channel();
    let for_capture = shared.clone();
    std::thread::Builder::new()
        .name("clappy-camera".into())
        .spawn(move || capture_loop(for_capture, tx))
        .map_err(|e| format!("camera thread: {e}"))?;
    let (w, h) = match rx.recv_timeout(Duration::from_secs(12)) {
        Ok(Ok(size)) => size,
        Ok(Err(why)) => {
            shared.stop.store(true, Ordering::Release);
            *shared.error.lock().unwrap_or_else(|p| p.into_inner()) = Some(why.clone());
            return Err(why);
        }
        Err(_) => {
            shared.stop.store(true, Ordering::Release);
            return Err("The camera did not start".into());
        }
    };
    *VIEW.lock().unwrap_or_else(|p| p.into_inner()) = Some(shared.clone());
    let for_faces = shared.clone();
    let _ = std::thread::Builder::new().name("clappy-camera-faces".into()).spawn(move || face_loop(for_faces));
    let for_window = shared.clone();
    std::thread::Builder::new()
        .name("clappy-camera-view".into())
        .spawn(move || window_loop(for_window, w, h))
        .map_err(|e| format!("camera window thread: {e}"))?;
    let end = Instant::now() + Duration::from_secs(3);
    while shared.hwnd.load(Ordering::Acquire) == 0 && Instant::now() < end && !shared.stop.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_millis(10));
    }
    let hwnd = shared.hwnd.load(Ordering::Acquire);
    if hwnd == 0 {
        return Err("The camera window did not open".into());
    }
    crate::ground::bring_to_front(HWND(hwnd as *mut _));
    Ok(())
}

pub fn close() {
    let taken = VIEW.lock().unwrap_or_else(|p| p.into_inner()).take();
    if let Some(v) = taken {
        v.stop.store(true, Ordering::Release);
        let h = v.hwnd.load(Ordering::Acquire);
        if h != 0 {
            unsafe {
                let _ = PostMessageW(Some(HWND(h as *mut _)), WM_CLOSE, WPARAM(0), LPARAM(0));
            }
        }
    }
}

/// Block until the view is closed (a one-shot run keeps the window up until then).
pub fn wait_closed() {
    while is_open() {
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn with_overlay(change: impl FnOnce(&mut Overlay)) {
    if let Some(v) = view() {
        change(&mut v.overlay.lock().unwrap_or_else(|p| p.into_inner()));
    }
}

pub fn set_label(label: Option<String>) {
    with_overlay(|o| o.label = label);
}

pub fn label() -> Option<String> {
    view().and_then(|v| v.overlay.lock().unwrap_or_else(|p| p.into_inner()).label.clone())
}

pub fn set_face_box(on: bool) {
    with_overlay(|o| o.face_box = on);
}

pub fn set_banner(lines: &[&str]) {
    with_overlay(|o| o.banner = lines.iter().map(|s| s.to_string()).collect());
}

/// A face is in view right now. Waits up to `wait` for one.
pub fn sees_face(wait: Duration) -> bool {
    let end = Instant::now() + wait;
    loop {
        let Some(v) = view() else { return false };
        if v.face.lock().unwrap_or_else(|p| p.into_inner()).is_some() {
            return true;
        }
        if Instant::now() >= end {
            return false;
        }
        std::thread::sleep(Duration::from_millis(30));
    }
}

pub fn frames_seen() -> u64 {
    view().map_or(0, |v| v.frames.load(Ordering::Acquire))
}

/// The current frame as the model should see it: the right way round, at most `max_edge`.
pub fn frame_for_model(max_edge: u32) -> Result<TurnFrame, String> {
    encode(&picture_now()?, max_edge)
}

/// The current frame at full size, the right way round (not mirrored): writing held up to
/// the camera reads correctly for the model.
pub fn picture_now() -> Result<Image, String> {
    let v = view().ok_or("The camera is off")?;
    let shown = v.frame.lock().unwrap_or_else(|p| p.into_inner()).clone().ok_or("No picture yet")?;
    let mut img = (*shown).clone();
    if std::env::var_os("CLIPPY_CAMERA_FILE").is_none() {
        let w = img.w as usize;
        for row in img.px.chunks_exact_mut(w * 4) {
            for x in 0..w / 2 {
                let (a, b) = (x * 4, (w - 1 - x) * 4);
                for k in 0..4 {
                    row.swap(a + k, b + k);
                }
            }
        }
    }
    Ok(img)
}

/// A picture as a JPEG for the model, at most `max_edge` on its long side.
pub fn encode(img: &Image, max_edge: u32) -> Result<TurnFrame, String> {
    let (dw, dh) = fit(img.w, img.h, max_edge);
    let small = downscale_fast(img, dw, dh);
    let jpeg = WicEncoder::new()?.encode_jpeg(&small, 82)?;
    Ok(TurnFrame { jpeg, width: small.w, height: small.h, grounding_text: None, activity_log: None })
}

/// The square of `img` centred on (`cx`, `cy`) with half-side `half`, kept inside the picture.
pub fn crop_square(img: &Image, cx: i32, cy: i32, half: i32) -> Image {
    let (w, h) = (img.w as i32, img.h as i32);
    let side = (2 * half).clamp(8, w.min(h));
    let x0 = (cx - side / 2).clamp(0, w - side);
    let y0 = (cy - side / 2).clamp(0, h - side);
    let mut out = Image::new(side as u32, side as u32);
    for y in 0..side as usize {
        let from = ((y0 as usize + y) * w as usize + x0 as usize) * 4;
        out.px[y * side as usize * 4..(y + 1) * side as usize * 4].copy_from_slice(&img.px[from..from + side as usize * 4]);
    }
    out
}

// ---------------------------------------------------------------------------------------
// Rock paper scissors

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hand {
    Rock,
    Paper,
    Scissors,
}

impl Hand {
    pub fn word(self) -> &'static str {
        match self {
            Hand::Rock => "rock",
            Hand::Paper => "paper",
            Hand::Scissors => "scissors",
        }
    }

    fn beats(self, other: Hand) -> bool {
        matches!((self, other), (Hand::Rock, Hand::Scissors) | (Hand::Paper, Hand::Rock) | (Hand::Scissors, Hand::Paper))
    }

    /// A throw nobody can predict, picked before the camera is looked at.
    fn random() -> Hand {
        use std::hash::{BuildHasher, Hasher};
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos()));
        [Hand::Rock, Hand::Paper, Hand::Scissors][(h.finish() % 3) as usize]
    }
}

pub const HAND_QUESTION: &str = "A person is playing rock paper scissors and holds one hand up to the camera. \
Fist = rock, flat open hand = paper, two fingers out = scissors. Which sign is the hand making? \
Answer with one word: rock, paper, scissors, or none if no hand sign is visible.";

/// Read the model's one-word answer.
pub fn hand_in(answer: &str) -> Option<Hand> {
    let low = answer.to_ascii_lowercase();
    let at = |w: &str| low.find(w);
    [(at("rock"), Hand::Rock), (at("paper"), Hand::Paper), (at("scissors"), Hand::Scissors)]
        .into_iter()
        .filter_map(|(i, h)| i.map(|i| (i, h)))
        .min_by_key(|(i, _)| *i)
        .map(|(_, h)| h)
}

pub const POINT_QUESTION: &str = "Find the hand that the person is holding up. Reply with only its centre \
point as x,y where x and y are numbers from 0 to 1000 and 0,0 is the top left corner. If there is no hand, reply none.";

/// The point in the model's answer ("(527, 840)"), in thousandths of the picture.
pub fn point_in(answer: &str) -> Option<(i32, i32)> {
    let mut nums = answer
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty() && s.len() <= 4)
        .filter_map(|s| s.parse::<i32>().ok());
    let (x, y) = (nums.next()?, nums.next()?);
    (x <= 1000 && y <= 1000).then_some((x, y))
}

/// A look at a picture: (picture, question, most tokens in the answer) -> the answer.
pub type Look<'a> = dyn FnMut(&TurnFrame, &str, u32) -> Result<String, String> + 'a;

/// Which sign the hand in `img` makes. A hand across the room is a few dozen pixels in the
/// picture the model gets, and a fist then reads as "paper" more often than not: so the
/// model first says where the hand is, and reads a close-up of that spot. On 45 hard test
/// frames (small, tilted, dim, blurred) that took it from 29 right to 42.
pub fn read_hand(img: &Image, look: &mut Look) -> Result<Option<Hand>, String> {
    let whole = encode(img, 448)?;
    if let Some((x, y)) = point_in(&look(&whole, POINT_QUESTION, 12)?) {
        let (cx, cy) = (x * img.w as i32 / 1000, y * img.h as i32 / 1000);
        let close = crop_square(img, cx, cy, img.h as i32 * 30 / 100);
        if let Some(hand) = hand_in(&look(&encode(&close, 448)?, HAND_QUESTION, 4)?) {
            return Ok(Some(hand));
        }
    }
    Ok(hand_in(&look(&whole, HAND_QUESTION, 4)?))
}

/// Play until one side has `wins` wins. `look` asks the model about a picture; `say`
/// speaks a word; `stop` ends the game early. Returns the line to tell the user.
pub fn play(
    wins: u32,
    look: &mut Look,
    say: &mut dyn FnMut(&str),
    stop: &dyn Fn() -> bool,
) -> Result<String, String> {
    PLAYED.store(true, Ordering::Release);
    let (mut you, mut me, mut misses) = (0u32, 0u32, 0u32);
    let pause = |ms: u64| -> bool {
        let end = Instant::now() + Duration::from_millis(ms);
        while Instant::now() < end {
            if stop() || !is_open() {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        true
    };
    let mut last = String::new();
    while you < wins && me < wins {
        for word in ["Rock", "Paper", "Scissors"] {
            set_banner(&[word]);
            say(word);
            if !pause(650) {
                set_banner(&[]);
                return Err("game stopped".into());
            }
        }
        let mine = Hand::random();
        set_banner(&["Shoot"]);
        say("Shoot");
        // The hand lands a beat after the word; a second look catches a late one.
        if !pause(450) {
            set_banner(&[]);
            return Err("game stopped".into());
        }
        let first = picture_now()?;
        let mine_line = format!("Clippy  {}", mine.word());
        set_banner(&["Shoot", &mine_line]);
        pause(350);
        let second = picture_now()?;
        let yours = match read_hand(&first, look)? {
            Some(h) => Some(h),
            None => read_hand(&second, look)?,
        };
        let Some(yours) = yours else {
            misses += 1;
            set_banner(&["No hand seen", "Hold it up to the camera"]);
            say("I did not see your hand");
            if misses >= 3 {
                pause(2_500);
                set_banner(&[]);
                return Err("no hand was seen in three tries".into());
            }
            if !pause(2_000) {
                set_banner(&[]);
                return Err("game stopped".into());
            }
            continue;
        };
        let outcome = if yours == mine {
            "Tie"
        } else if yours.beats(mine) {
            you += 1;
            "You win"
        } else {
            me += 1;
            "Clippy wins"
        };
        let your_line = format!("You  {}", yours.word());
        let score = format!("You {you}  Clippy {me}");
        set_banner(&[outcome, &your_line, &mine_line, &score]);
        say(&format!("{}. {}", mine.word(), outcome));
        last = format!("You: {}. Clippy: {}. {outcome}.", yours.word(), mine.word());
        if you < wins && me < wins && !pause(2_600) {
            set_banner(&[]);
            return Err("game stopped".into());
        }
    }
    // The result stays up for a moment, then the view is plain again.
    std::thread::spawn(|| {
        std::thread::sleep(Duration::from_secs(6));
        with_overlay(|o| {
            if o.banner.first().is_some_and(|l| matches!(l.as_str(), "Tie" | "You win" | "Clippy wins")) {
                o.banner.clear();
            }
        });
    });
    Ok(if wins > 1 { format!("{last} Final: you {you}, Clippy {me}.") } else { last })
}

// ---------------------------------------------------------------------------------------
// Any game: the model plans it once, the steps below run it

/// How to host one camera activity. Written by the model from the user's sentence, so a new
/// game needs no new code: it is put together from what Clippy can do with a camera (count
/// down, secretly pick one of its options, look once and answer a question, say who won).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    pub title: String,
    /// Keep watching and speak when something happens, instead of playing rounds.
    pub watch: bool,
    pub countdown: Vec<String>,
    /// What Clippy picks from, unseen, each round (empty: it picks nothing).
    pub options: Vec<String>,
    /// The question answered from the picture; `{clippy}` stands for Clippy's pick.
    pub look: String,
    pub answers: Vec<String>,
    pub rules: String,
    pub rounds: u32,
    /// Watching: said each time the answer turns to yes; `{count}` is how often so far.
    pub say: String,
}

pub const PLAN_SYSTEM: &str = r#"You turn a request for a camera game or activity into a JSON plan for Clippy, a game host with a webcam pointed at the player.
Each round Clippy can: say countdown words, secretly pick one of its own options at random, look at the player once and answer one short question about the picture, then say who won.
Reply with only a JSON object with these keys:
"title": short name of the activity
"kind": "rounds" for a game or anything done a set number of times, "watch" to keep watching and speak each time something happens
"countdown": words Clippy says before the player acts, [] if none
"clippy_options": what Clippy secretly picks from each round, [] if Clippy picks nothing
"look": one question Clippy answers from a single picture, answerable in one or two words; it may contain {clippy} for Clippy's pick. For "watch" it must be a yes or no question about what the picture shows right now
"answers": the allowed answers to "look", [] if any short answer is fine
"rules": one or two sentences: who wins a round, or what Clippy tells the player
"rounds": number of rounds, 1 if not said
"say": for "watch" only: what Clippy says each time the answer to "look" turns to yes; {count} is how many times so far

Request: play rock paper scissors
{"title":"Rock paper scissors","kind":"rounds","countdown":["Rock","Paper","Scissors","Shoot"],"clippy_options":["rock","paper","scissors"],"look":"Which hand sign is the player making: rock (fist), paper (flat hand) or scissors (two fingers)?","answers":["rock","paper","scissors"],"rules":"Rock beats scissors, scissors beats paper, paper beats rock. The same sign is a tie.","rounds":1,"say":""}

Request: tell me when I stand up
{"title":"Stand up watch","kind":"watch","countdown":[],"clippy_options":[],"look":"Is the person standing up? yes or no","answers":["yes","no"],"rules":"","rounds":1,"say":"You stood up"}

Request: count my jumping jacks
{"title":"Jumping jacks","kind":"watch","countdown":[],"clippy_options":[],"look":"Are the person's hands above their head? yes or no","answers":["yes","no"],"rules":"","rounds":1,"say":"{count}"}

Request: tell me how many fingers I hold up, three times
{"title":"Finger count","kind":"rounds","countdown":["Ready","Show"],"clippy_options":[],"look":"How many fingers is the person holding up?","answers":["0","1","2","3","4","5"],"rules":"Clippy says the number it sees.","rounds":3,"say":""}

Request: guess what I'm holding
{"title":"What is it","kind":"rounds","countdown":[],"clippy_options":[],"look":"What object is the person holding up?","answers":[],"rules":"Clippy names what it sees.","rounds":1,"say":""}

Request: let's play copy me, three rounds
{"title":"Copy me","kind":"rounds","countdown":["Ready","Go"],"clippy_options":["touch your nose","raise both hands","cover your eyes","wave"],"look":"Is the person doing this: {clippy}? yes or no","answers":["yes","no"],"rules":"Clippy says its pick out loud first. The player wins the round if the answer is yes.","rounds":3,"say":""}"#;

/// Read the model's plan. `None` when it is not a usable one.
pub fn plan_from(text: &str) -> Option<Plan> {
    let (a, b) = (text.find('{')?, text.rfind('}')?);
    let v: serde_json::Value = serde_json::from_str(text.get(a..=b)?).ok()?;
    let line = |key: &str, max: usize| -> String {
        v[key].as_str().unwrap_or("").trim().chars().take(max).collect()
    };
    let list = |key: &str, most: usize| -> Vec<String> {
        v[key]
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .filter_map(|i| i.as_str().map(str::to_string).or_else(|| i.as_i64().map(|n| n.to_string())))
                    .map(|s| s.trim().chars().take(40).collect::<String>())
                    .filter(|s| !s.is_empty())
                    .take(most)
                    .collect()
            })
            .unwrap_or_default()
    };
    let plan = Plan {
        title: line("title", 40),
        watch: v["kind"].as_str().is_some_and(|k| k.eq_ignore_ascii_case("watch")),
        countdown: list("countdown", 6),
        options: list("clippy_options", 12),
        look: line("look", 240),
        answers: list("answers", 12),
        rules: line("rules", 300),
        rounds: v["rounds"].as_u64().unwrap_or(1).clamp(1, 10) as u32,
        say: line("say", 80),
    };
    (!plan.title.is_empty() && plan.look.len() >= 8).then_some(plan)
}

/// Text in, text out: (instructions, request, most tokens in the answer).
pub type Think<'a> = dyn FnMut(&str, &str, u32) -> Result<String, String> + 'a;

/// The plan for a request: the one made last time for the same words, or a new one.
pub fn plan_for(request: &str, think: &mut Think) -> Result<Plan, String> {
    if let Some((asked, plan)) = LAST_PLAN.lock().unwrap_or_else(|p| p.into_inner()).clone()
        && asked.eq_ignore_ascii_case(request)
    {
        return Ok(plan);
    }
    let answer = think(PLAN_SYSTEM, &format!("Request: {request}"), 320)?;
    let plan = plan_from(&answer).ok_or("I could not work out how to play that")?;
    eprintln!("[camera] plan: {plan:?}");
    *LAST_PLAN.lock().unwrap_or_else(|p| p.into_inner()) = Some((request.to_string(), plan.clone()));
    Ok(plan)
}

/// Which of `answers` the model's words mean (longest first, so "thumbs down" is not "thumbs").
fn pick_answer(said: &str, answers: &[String]) -> Option<String> {
    let low = said.to_ascii_lowercase();
    let words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
    let mut sorted: Vec<&String> = answers.iter().collect();
    sorted.sort_by_key(|a| std::cmp::Reverse(a.len()));
    for a in sorted {
        let al = a.to_ascii_lowercase();
        let as_word = al.parse::<usize>().ok().and_then(|n| words.get(n).copied());
        let whole = |needle: &str| {
            low.match_indices(needle).any(|(i, _)| {
                let before = low[..i].chars().next_back().is_none_or(|c| !c.is_alphanumeric());
                let after = low[i + needle.len()..].chars().next().is_none_or(|c| !c.is_alphanumeric());
                before && after
            })
        };
        if whole(&al) || as_word.is_some_and(whole) {
            return Some(a.clone());
        }
    }
    None
}

/// Answer `question` from the picture. A question about a hand is answered from a close-up
/// of the hand (see `read_hand`). `None` = nothing to answer it from.
fn see(img: &Image, question: &str, answers: &[String], look: &mut Look) -> Result<Option<String>, String> {
    let ask = if answers.is_empty() {
        format!("{question} Answer in at most four words, or none if it cannot be seen.")
    } else {
        format!("{question} Answer with only one of: {}; or none if it cannot be seen.", answers.join(", "))
    };
    let tokens = if answers.is_empty() { 14 } else { 6 };
    let read = |said: String| -> Option<String> {
        let said = said.trim().trim_end_matches('.').to_string();
        if said.is_empty() || said.eq_ignore_ascii_case("none") {
            return None;
        }
        if answers.is_empty() { Some(said) } else { pick_answer(&said, answers) }
    };
    let whole = encode(img, 448)?;
    let low = question.to_ascii_lowercase();
    let about_hand = ["hand", "finger", "thumb", "fist", "sign", "gesture"].iter().any(|w| low.contains(w));
    if about_hand && let Some((x, y)) = point_in(&look(&whole, POINT_QUESTION, 12)?) {
        let close = crop_square(img, x * img.w as i32 / 1000, y * img.h as i32 / 1000, img.h as i32 * 30 / 100);
        if let Some(answer) = read(look(&encode(&close, 448)?, &ask, tokens)?) {
            return Ok(Some(answer));
        }
    }
    Ok(read(look(&whole, &ask, tokens)?))
}

fn is_rps(plan: &Plan) -> bool {
    let mut o: Vec<String> = plan.options.iter().map(|s| s.to_ascii_lowercase()).collect();
    o.sort();
    o == ["paper", "rock", "scissors"]
}

/// Who takes the round: `Some(true)` the player, `Some(false)` Clippy, `None` a tie.
fn judge(plan: &Plan, player: &str, clippy: &str, announced: bool, think: &mut Think) -> Result<Option<bool>, String> {
    if announced {
        // "Is the person doing this: ...?": doing it wins.
        return Ok(Some(player.eq_ignore_ascii_case("yes")));
    }
    if is_rps(plan) {
        let hand = |s: &str| hand_in(s);
        return Ok(match (hand(player), hand(clippy)) {
            (Some(p), Some(c)) if p == c => None,
            (Some(p), Some(c)) => Some(p.beats(c)),
            _ => None,
        });
    }
    let ask = format!(
        "Game: {}. Rules: {}\nThis round the player showed: {player}. Clippy picked: {clippy}.\nWho wins this round? Answer with one word: player, clippy or tie.",
        plan.title, plan.rules
    );
    let said = think("You are the referee of a simple game. Apply the rules exactly.", &ask, 4)?.to_ascii_lowercase();
    Ok(if said.contains("tie") || said.contains("draw") {
        None
    } else if said.contains("player") {
        Some(true)
    } else if said.contains("clippy") {
        Some(false)
    } else {
        None
    })
}

/// Host the activity in `plan` on the camera view. Returns the line to tell the user.
pub fn run_plan(
    plan: &Plan,
    look: &mut Look,
    think: &mut Think,
    say: &mut dyn FnMut(&str),
    stop: &dyn Fn() -> bool,
) -> Result<String, String> {
    let pause = |ms: u64| -> bool {
        let end = Instant::now() + Duration::from_millis(ms);
        while Instant::now() < end {
            if stop() || !is_open() {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        true
    };
    let stopped = || {
        set_banner(&[]);
        Err::<String, String>(format!("{} stopped", plan.title))
    };

    if plan.watch {
        // Look again and again; speak when the answer turns to yes (or, for other answers,
        // when it changes). Ends on the first yes unless it is counting, after 90 s, on
        // double Esc, or when the camera view is closed.
        let yes_no = plan.answers.iter().any(|a| a.eq_ignore_ascii_case("yes"));
        let counting = plan.say.contains("{count}");
        let limit = std::env::var("CLIPPY_WATCH_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(90u64);
        let end = Instant::now() + Duration::from_secs(limit);
        let (mut count, mut last) = (0u32, String::new());
        set_banner(&[&plan.title]);
        while Instant::now() < end {
            if stop() || !is_open() {
                break;
            }
            let answer = see(&picture_now()?, &plan.look, &plan.answers, look)?.unwrap_or_default().to_ascii_lowercase();
            if yes_no {
                if answer == "yes" && last != "yes" {
                    count += 1;
                    let line = if plan.say.is_empty() { plan.title.clone() } else { plan.say.replace("{count}", &count.to_string()) };
                    set_banner(&[&line]);
                    say(&line);
                    if !counting && count >= plan.rounds {
                        pause(2_000);
                        break;
                    }
                }
            } else if !answer.is_empty() && answer != last {
                set_banner(&[&answer]);
                say(&answer);
            }
            if !answer.is_empty() {
                last = answer;
            }
            if !pause(250) {
                break;
            }
        }
        set_banner(&[]);
        return Ok(if !yes_no {
            format!("{} ended", plan.title)
        } else if counting {
            format!("{}: {count}", plan.title)
        } else if count > 0 {
            if plan.say.is_empty() { plan.title.clone() } else { plan.say.clone() }
        } else {
            format!("{}: not seen", plan.title)
        });
    }

    let announced = plan.look.contains("{clippy}");
    let competitive = !plan.options.is_empty();
    let (mut you, mut clippy_wins, mut misses, mut played, mut extra) = (0u32, 0u32, 0u32, 0u32, 0u32);
    let mut last = String::new();
    while played < plan.rounds + extra {
        let pick = if competitive {
            use std::hash::{BuildHasher, Hasher};
            let mut h = std::collections::hash_map::RandomState::new().build_hasher();
            h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos()));
            Some(plan.options[(h.finish() % plan.options.len() as u64) as usize].clone())
        } else {
            None
        };
        if announced && let Some(p) = &pick {
            set_banner(&[p]);
            say(p);
            if !pause(1_400) {
                return stopped();
            }
        }
        for word in &plan.countdown {
            match (&pick, announced) {
                (Some(p), true) => set_banner(&[word, p]),
                _ => set_banner(&[word]),
            }
            say(word);
            if !pause(650) {
                return stopped();
            }
        }
        // The move lands a beat after the last word.
        if !pause(450) {
            return stopped();
        }
        let picture = picture_now()?;
        let pick_line = pick.as_ref().map(|p| format!("Clippy  {p}"));
        if !announced && let Some(line) = &pick_line {
            set_banner(&[plan.countdown.last().map_or(plan.title.as_str(), String::as_str), line]);
        }
        let question = plan.look.replace("{clippy}", pick.as_deref().unwrap_or(""));
        let Some(answer) = see(&picture, &question, &plan.answers, look)? else {
            misses += 1;
            set_banner(&["Not seen", "Show it to the camera"]);
            say("I could not see it");
            if misses >= 3 {
                pause(2_500);
                set_banner(&[]);
                return Err("nothing was seen in three tries".into());
            }
            if !pause(2_000) {
                return stopped();
            }
            continue;
        };
        played += 1;
        if !competitive {
            // Nothing to win: Clippy says what it saw.
            set_banner(&[&answer]);
            say(&answer);
            last = answer;
        } else {
            let pick = pick.unwrap_or_default();
            let outcome = match judge(plan, &answer, &pick, announced, think)? {
                Some(true) => {
                    you += 1;
                    "You win"
                }
                Some(false) => {
                    clippy_wins += 1;
                    "Clippy wins"
                }
                None => {
                    // A single round that ends level is played once more.
                    if plan.rounds == 1 && extra < 2 {
                        extra += 1;
                    }
                    "Tie"
                }
            };
            let score = format!("You {you}  Clippy {clippy_wins}");
            if announced {
                set_banner(&[outcome, &pick, &score]);
                last = format!("{pick}: {outcome}.");
            } else {
                let your_line = format!("You  {answer}");
                set_banner(&[outcome, &your_line, pick_line.as_deref().unwrap_or(""), &score]);
                last = format!("You: {answer}. Clippy: {pick}. {outcome}.");
            }
            say(&format!("{pick}. {outcome}"));
        }
        if played < plan.rounds + extra && !pause(2_600) {
            return stopped();
        }
    }
    std::thread::spawn(|| {
        std::thread::sleep(Duration::from_secs(6));
        set_banner(&[]);
    });
    Ok(if competitive && plan.rounds > 1 {
        format!("{last} Final: you {you}, Clippy {clippy_wins}.")
    } else {
        last
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plan_is_read_from_what_the_model_wrote() {
        let plan = plan_from(
            r#"Here you go: {"title":"Thumbs","kind":"rounds","countdown":["Ready","Go"],"clippy_options":["thumbs up","thumbs down"],
            "look":"Is the thumb up or down?","answers":["thumbs up","thumbs down"],"rules":"Match wins.","rounds":3,"say":""}"#,
        )
        .unwrap();
        assert_eq!((plan.title.as_str(), plan.watch, plan.rounds), ("Thumbs", false, 3));
        assert_eq!(plan.options, ["thumbs up", "thumbs down"]);
        let watch = plan_from(r#"{"title":"Smile","kind":"watch","look":"Is the person smiling? yes or no","answers":["yes","no"],"rounds":99,"say":"You smiled"}"#).unwrap();
        assert!(watch.watch && watch.rounds == 10 && watch.options.is_empty());
        assert_eq!(plan_from("I cannot do that"), None);
        assert_eq!(plan_from(r#"{"title":"","look":"x"}"#), None);

        let answers: Vec<String> = ["thumbs up", "thumbs down", "2", "5"].iter().map(|s| s.to_string()).collect();
        assert_eq!(pick_answer("Thumbs down.", &answers).as_deref(), Some("thumbs down"));
        assert_eq!(pick_answer("two fingers", &answers).as_deref(), Some("2"));
        assert_eq!(pick_answer("25", &answers), None);
        assert_eq!(pick_answer("a cat", &answers), None);
    }

    #[test]
    fn camera_sentences() {
        assert_eq!(parse("let's play simon says"), Some(Cmd::Activity("let's play simon says".into())));
        assert_eq!(parse("play odds and evens with me"), Some(Cmd::Activity("play odds and evens with me".into())));
        assert_eq!(parse("tell me when I smile"), Some(Cmd::Activity("tell me when I smile".into())));
        assert_eq!(parse("count how many times I raise my hand"), Some(Cmd::Activity("count how many times I raise my hand".into())));
        assert_eq!(parse("say cheese when I wave at you"), Some(Cmd::Activity("say cheese when I wave at you".into())));
        assert_eq!(
            parse("let's play rock paper scissors lizard spock"),
            Some(Cmd::Activity("let's play rock paper scissors lizard spock".into()))
        );
        for media in ["let's play some music", "play despacito", "play the next video", "play lofi on youtube with me"] {
            assert_eq!(parse(media), None, "{media}");
        }
        assert_eq!(parse("play rock paper scissors"), Some(Cmd::Play { wins: 1 }));
        assert_eq!(parse("Let's play rock, paper, scissors!"), Some(Cmd::Play { wins: 1 }));
        assert_eq!(parse("rock paper scissors best of 3"), Some(Cmd::Play { wins: 2 }));
        assert_eq!(parse("show me the camera"), Some(Cmd::Show));
        assert_eq!(parse("can you see me?"), Some(Cmd::Show));
        assert_eq!(parse("place my name over my head"), Some(Cmd::Label(None)));
        assert_eq!(parse("put my name above my head in the camera view"), Some(Cmd::Label(None)));
        assert_eq!(parse("put the name Zeke over my head"), Some(Cmd::Label(Some("Zeke".into()))));
        assert_eq!(parse("write \"Boss\" above me"), Some(Cmd::Label(Some("Boss".into()))));
        assert_eq!(parse("label me as Captain"), Some(Cmd::Label(Some("Captain".into()))));
        assert_eq!(parse("call me Zeke"), Some(Cmd::SetName("Zeke".into())));
        assert_eq!(parse("draw a box around my face"), Some(Cmd::FaceBox(true)));
        assert_eq!(parse("what am I holding?"), Some(Cmd::Ask("what am I holding".into())));
        assert_eq!(parse("how many fingers am I holding up"), Some(Cmd::Ask("how many fingers am I holding up".into())));
        assert_eq!(parse("what do you see on camera"), Some(Cmd::Ask("what do you see on camera".into())));
    }

    #[test]
    fn other_sentences_are_not_camera_commands() {
        for prompt in [
            "open camera",          // the Windows Camera app
            "open the camera app",
            "close camera",         // nothing of ours is open
            "again",
            "put 42 in the amount field",
            "type alice in the name field",
            "clear the notes box",
            "what is the weather",
            "what does this say on my screen",
            "put the cursor over the button",
            "play some music",
            "remove the label",
        ] {
            assert_eq!(parse(prompt), None, "{prompt}");
        }
    }

    #[test]
    fn hands_and_who_wins() {
        assert_eq!(hand_in("Scissors."), Some(Hand::Scissors));
        assert_eq!(hand_in("rock"), Some(Hand::Rock));
        assert_eq!(hand_in("The hand shows paper, not rock"), Some(Hand::Paper));
        assert_eq!(hand_in("none"), None);
        assert_eq!(point_in("(527, 840)"), Some((527, 840)));
        assert_eq!(point_in("316,826"), Some((316, 826)));
        assert_eq!(point_in("none"), None);
        assert_eq!(point_in("x=1200, y=40"), None);
        // a close-up never leaves the picture
        let img = Image::new(64, 36);
        for (cx, cy) in [(0, 0), (63, 35), (32, 18), (-50, 400)] {
            let c = crop_square(&img, cx, cy, 10);
            assert_eq!((c.w, c.h, c.px.len()), (20, 20, 20 * 20 * 4));
        }
        assert_eq!(crop_square(&img, 30, 10, 500).w, 36);
        assert!(Hand::Rock.beats(Hand::Scissors) && Hand::Scissors.beats(Hand::Paper) && Hand::Paper.beats(Hand::Rock));
        assert!(!Hand::Rock.beats(Hand::Paper) && !Hand::Rock.beats(Hand::Rock));
        let throws: Vec<Hand> = (0..60).map(|_| Hand::random()).collect();
        for h in [Hand::Rock, Hand::Paper, Hand::Scissors] {
            assert!(throws.contains(&h), "{h:?} never thrown in 60");
        }
    }

    #[test]
    fn a_name_with_accents_is_a_name() {
        for name in ["Zoë Kovačić", "Renée Dvořák", "Ёлка Иванова", "日本語の名前です", "😀😀😀😀"] {
            assert_eq!(parse(&format!("call me {name}")), Some(Cmd::SetName(name.into())));
            assert_eq!(parse(&format!("label me as {name}")), Some(Cmd::Label(Some(name.into()))));
        }
    }
}

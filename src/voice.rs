//! Pure-Rust local conversational voice I/O (zero downloads, zero cloud):
//! - Instant `< 40 ms` Text-to-Speech via Windows SAPI `ISpVoice` with barge-in cancellation
//! - Offline continuous Speech-to-Text via Windows SAPI 5.4 `SpInprocRecognizer` + default mic.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

use windows::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
use windows::Win32::Media::Speech::{
    ISpObjectToken, ISpObjectTokenCategory, ISpRecoResult, ISpRecognizer, ISpVoice,
    SPCAT_AUDIOIN, SPCAT_RECOGNIZERS, SPCAT_VOICES, SPEI_END_SR_STREAM, SPEI_HYPOTHESIS,
    SPEI_RECOGNITION, SPET_LPARAM_IS_OBJECT, SPET_LPARAM_IS_POINTER, SPET_LPARAM_IS_STRING,
    SPET_LPARAM_IS_TOKEN, SPEVENT, SPLO_STATIC, SPRS_ACTIVE, SPRS_INACTIVE, SPVOICESTATUS,
    SpInprocRecognizer, SpObjectToken, SpObjectTokenCategory, SpVoice,
};
use windows::Win32::System::Com::{
    CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
    CoUninitialize,
};
use windows::Win32::System::Threading::WaitForSingleObject;
use windows::core::{IUnknown, Interface, PCWSTR, PWSTR, w};

/// `SPF_ASYNC | SPF_PURGEBEFORESPEAK`
const SPF_ASYNC_PURGE: u32 = 1 | 2;
/// `SPFEI_FLAGCHECK`
const SPFEI_FLAGCHECK: u64 = (1 << 30) | (1 << 33);
const SP_GETWHOLEPHRASE: u32 = u32::MAX;

/// Sanitize assistant output into crisp plain spoken text (strips tool tags, code blocks, URLs).
pub fn clean_for_speech(raw: &str) -> String {
    let mut s = raw.to_string();
    while let Some(a) = s.find("<tool_call>") {
        let end = s[a..]
            .find("</tool_call>")
            .map(|e| a + e + "</tool_call>".len())
            .unwrap_or(s.len());
        s.replace_range(a..end, " ");
    }
    while let Some(a) = s.find("```") {
        let end = s[a + 3..]
            .find("```")
            .map(|e| a + 3 + e + 3)
            .unwrap_or(s.len());
        s.replace_range(a..end, " ");
    }
    let cleaned: String = s
        .chars()
        .filter_map(|c| match c {
            '*' | '`' | '\0' => None,
            '#' | '_' | '\n' | '\r' | '\t' => Some(' '),
            other => Some(other),
        })
        .collect();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed.chars().take(420).collect()
}

struct ComMta(bool);
impl ComMta {
    fn enter() -> Self {
        let ok = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED).is_ok() };
        Self(ok)
    }
}
impl Drop for ComMta {
    fn drop(&mut self) {
        if self.0 {
            unsafe {
                CoUninitialize();
            }
        }
    }
}

#[derive(Default)]
struct SpeakSlot {
    next: Option<String>,
    quit: bool,
}

/// Non-blocking `< 40 ms` local SAPI speaker with instant barge-in (`stop()`).
#[derive(Clone)]
pub struct SpeakerHandle {
    slot: Arc<(Mutex<SpeakSlot>, Condvar)>,
    speaking: Arc<AtomicBool>,
    /// The speech thread runs (false for a disabled handle, or when SAPI did not start).
    alive: Arc<AtomicBool>,
}

impl SpeakerHandle {
    pub fn disabled() -> Self {
        Self {
            slot: Arc::new((Mutex::new(SpeakSlot::default()), Condvar::new())),
            speaking: Arc::new(AtomicBool::new(false)),
            alive: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Say `text` and return once it has been said (at most `max`): a one-shot run used to
    /// exit 900 ms after starting, cutting longer sentences off, and idling after short ones.
    pub fn speak_and_wait(&self, text: &str, max: Duration) {
        self.speak(text);
        let end = std::time::Instant::now() + max;
        while self.alive.load(Ordering::Acquire) && std::time::Instant::now() < end {
            let queued = self.slot.0.lock().map(|g| g.next.is_some()).unwrap_or(false);
            if !queued && !self.speaking.load(Ordering::Acquire) {
                break;
            }
            std::thread::sleep(Duration::from_millis(30));
        }
    }

    pub fn speak(&self, text: &str) {
        let clean = clean_for_speech(text);
        if clean.is_empty() {
            return;
        }
        if let Ok(mut g) = self.slot.0.lock() {
            g.next = Some(clean);
        }
        self.slot.1.notify_all();
    }

    pub fn stop(&self) {
        if let Ok(mut g) = self.slot.0.lock() {
            g.next = Some(String::new());
        }
        self.speaking.store(false, Ordering::Release);
        self.slot.1.notify_all();
    }

    pub fn is_speaking(&self) -> bool {
        self.speaking.load(Ordering::Acquire)
    }
}

pub struct Speaker {
    handle: SpeakerHandle,
    thread: Option<JoinHandle<()>>,
}

impl Speaker {
    pub fn start() -> Self {
        let slot = Arc::new((Mutex::new(SpeakSlot::default()), Condvar::new()));
        let speaking = Arc::new(AtomicBool::new(false));
        let alive = Arc::new(AtomicBool::new(true));
        let s2 = slot.clone();
        let sp2 = speaking.clone();
        let alive2 = alive.clone();
        let thread = std::thread::Builder::new()
            .name("clappy-tts".into())
            .spawn(move || {
                let _com = ComMta::enter();
                let Ok(voice) = (unsafe { CoCreateInstance::<_, ISpVoice>(&SpVoice, None, CLSCTX_ALL) }) else {
                    alive2.store(false, Ordering::Release);
                    return;
                };
                // Prefer Zira / natural voice when available, slightly brisk (+1 rate) for responsiveness.
                unsafe {
                    let _ = voice.SetRate(1);
                    if let Ok(cat) = CoCreateInstance::<_, ISpObjectTokenCategory>(&SpObjectTokenCategory, None, CLSCTX_ALL)
                        && cat.SetId(SPCAT_VOICES, false).is_ok()
                        && let Ok(tokens) = cat.EnumTokens(PCWSTR::null(), PCWSTR::null())
                    {
                        let mut count = 0u32;
                        let _ = tokens.GetCount(&mut count);
                        for i in 0..count {
                            if let Ok(tok) = tokens.Item(i)
                                && let Ok(p) = tok.GetStringValue(PCWSTR::null())
                                && !p.is_null()
                            {
                                let desc = p.to_string().unwrap_or_default().to_ascii_lowercase();
                                CoTaskMemFree(Some(p.0 as *const c_void));
                                if desc.contains("zira") || desc.contains("aria") || desc.contains("jenny") {
                                    let _ = voice.SetVoice(&tok);
                                    break;
                                }
                            }
                        }
                    }
                }

                loop {
                    let msg = {
                        let Ok(mut g) = s2.0.lock() else { break };
                        while g.next.is_none() && !g.quit {
                            let res = s2.1.wait_timeout(g, Duration::from_millis(120));
                            g = match res {
                                Ok((guard, _)) => guard,
                                Err(p) => p.into_inner().0,
                            };
                            if sp2.load(Ordering::Acquire) {
                                let mut st = SPVOICESTATUS::default();
                                if unsafe { voice.GetStatus(&mut st, std::ptr::null_mut()) }.is_ok()
                                    && st.dwRunningState == 1
                                {
                                    sp2.store(false, Ordering::Release);
                                }
                            }
                        }
                        if g.quit {
                            break;
                        }
                        // Speaking from the moment it is taken: a waiter never sees neither.
                        let next = g.next.take();
                        if next.is_some() {
                            sp2.store(true, Ordering::Release);
                        }
                        next
                    };
                    if let Some(txt) = msg {
                        let wide: Vec<u16> = txt.encode_utf16().chain(std::iter::once(0)).collect();
                        let _ = unsafe { voice.Speak(PCWSTR(wide.as_ptr()), SPF_ASYNC_PURGE, None) };
                        sp2.store(!txt.is_empty(), Ordering::Release);
                    }
                }
                let empty: [u16; 1] = [0];
                let _ = unsafe { voice.Speak(PCWSTR(empty.as_ptr()), SPF_ASYNC_PURGE, None) };
                sp2.store(false, Ordering::Release);
                alive2.store(false, Ordering::Release);
            })
            .ok();
        if thread.is_none() {
            alive.store(false, Ordering::Release);
        }

        Self {
            handle: SpeakerHandle { slot, speaking, alive },
            thread,
        }
    }

    pub fn handle(&self) -> SpeakerHandle {
        self.handle.clone()
    }
}

impl Drop for Speaker {
    fn drop(&mut self) {
        if let Ok(mut g) = self.handle.slot.0.lock() {
            g.quit = true;
        }
        self.handle.slot.1.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[derive(Clone, Debug)]
pub enum VoiceEvent {
    Ready,
    Partial(String),
    Final(String),
    Error(String),
}

unsafe fn default_sapi_token(category_id: PCWSTR) -> Result<ISpObjectToken, String> {
    unsafe {
        let cat: ISpObjectTokenCategory =
            CoCreateInstance(&SpObjectTokenCategory, None, CLSCTX_ALL)
                .map_err(|e| format!("SAPI category failed: 0x{:08X}", e.code().0 as u32))?;
        cat.SetId(category_id, false)
            .map_err(|_| "Windows Speech category unavailable".to_string())?;
        let id = cat
            .GetDefaultTokenId()
            .map_err(|_| "no default Windows Speech device or engine".to_string())?;
        let tok: ISpObjectToken = CoCreateInstance(&SpObjectToken, None, CLSCTX_ALL)
            .map_err(|e| format!("SpObjectToken failed: 0x{:08X}", e.code().0 as u32))?;
        let ok = tok.SetId(PCWSTR::null(), PCWSTR(id.0), false).is_ok();
        CoTaskMemFree(Some(id.0 as *const c_void));
        if ok {
            Ok(tok)
        } else {
            Err("failed to bind SAPI token".into())
        }
    }
}

unsafe fn extract_phrase(result: &ISpRecoResult) -> Option<String> {
    let mut text = PWSTR::null();
    unsafe {
        result
            .GetText(SP_GETWHOLEPHRASE, SP_GETWHOLEPHRASE, true, &mut text, None)
            .ok()?;
        if text.is_null() {
            return None;
        }
        let out = text.to_string().ok();
        CoTaskMemFree(Some(text.0 as *const c_void));
        out
    }
}

/// Offline continuous microphone speech listener using Windows SAPI 5.4 desktop recognizer.
pub struct VoiceListener {
    stop_flag: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl VoiceListener {
    pub fn start(tx: mpsc::Sender<VoiceEvent>) -> Self {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop2 = stop_flag.clone();
        let thread = std::thread::Builder::new()
            .name("clappy-stt".into())
            .spawn(move || {
                let _com = ComMta::enter();
                let res = unsafe { Self::run_loop(&stop2, &tx) };
                if let Err(e) = res {
                    let _ = tx.send(VoiceEvent::Error(e));
                }
            })
            .ok();
        Self { stop_flag, thread }
    }

    unsafe fn run_loop(stop: &AtomicBool, tx: &mpsc::Sender<VoiceEvent>) -> Result<(), String> {
        unsafe {
            let reco_tok = default_sapi_token(SPCAT_RECOGNIZERS)?;
            let audio_tok = default_sapi_token(SPCAT_AUDIOIN)?;
            let recognizer: ISpRecognizer = CoCreateInstance(&SpInprocRecognizer, None, CLSCTX_ALL)
                .map_err(|e| format!("SpInprocRecognizer failed: 0x{:08X}", e.code().0 as u32))?;
            recognizer
                .SetRecognizer(&reco_tok)
                .map_err(|e| format!("SetRecognizer failed: 0x{:08X}", e.code().0 as u32))?;
            let _ = recognizer.SetPropertyNum(w!("AdaptationOn"), 0);
            recognizer
                .SetInput(&audio_tok, true)
                .map_err(|e| format!("SetInput(mic) failed: 0x{:08X}", e.code().0 as u32))?;
            let ctx = recognizer
                .CreateRecoContext()
                .map_err(|e| format!("CreateRecoContext failed: 0x{:08X}", e.code().0 as u32))?;
            let interest = SPFEI_FLAGCHECK
                | (1u64 << SPEI_HYPOTHESIS.0)
                | (1u64 << SPEI_RECOGNITION.0)
                | (1u64 << SPEI_END_SR_STREAM.0);
            ctx.SetInterest(interest, interest)
                .map_err(|e| format!("SetInterest failed: 0x{:08X}", e.code().0 as u32))?;
            ctx.SetNotifyWin32Event()
                .map_err(|e| format!("SetNotifyWin32Event failed: 0x{:08X}", e.code().0 as u32))?;
            let ev_handle = ctx.GetNotifyEventHandle();
            let grammar = ctx
                .CreateGrammar(0)
                .map_err(|e| format!("CreateGrammar failed: 0x{:08X}", e.code().0 as u32))?;
            grammar
                .LoadDictation(PCWSTR::null(), SPLO_STATIC)
                .map_err(|e| format!("LoadDictation failed: 0x{:08X}", e.code().0 as u32))?;
            grammar
                .SetDictationState(SPRS_ACTIVE)
                .map_err(|e| format!("SetDictationState failed: 0x{:08X}", e.code().0 as u32))?;

            let _ = tx.send(VoiceEvent::Ready);

            while !stop.load(Ordering::Acquire) {
                let w = WaitForSingleObject(HANDLE(ev_handle.0), 120);
                if w != WAIT_OBJECT_0 {
                    continue;
                }
                loop {
                    let mut ev = SPEVENT::default();
                    let mut fetched = 0u32;
                    if ctx.GetEvents(1, &mut ev, &mut fetched).is_err() || fetched == 0 {
                        break;
                    }
                    let id = ev._bitfield & 0xFFFF;
                    let kind = (ev._bitfield >> 16) & 0xFFFF;
                    let ptr = ev.lParam.0 as *mut c_void;
                    if (kind == SPET_LPARAM_IS_OBJECT.0 || kind == SPET_LPARAM_IS_TOKEN.0)
                        && !ptr.is_null()
                    {
                        let obj = IUnknown::from_raw(ptr);
                        if (id == SPEI_HYPOTHESIS.0 || id == SPEI_RECOGNITION.0)
                            && let Ok(res) = obj.cast::<ISpRecoResult>()
                            && let Some(phrase) = extract_phrase(&res)
                        {
                            let trimmed = phrase.trim().to_string();
                            if !trimmed.is_empty() {
                                let msg = if id == SPEI_HYPOTHESIS.0 {
                                    VoiceEvent::Partial(trimmed)
                                } else {
                                    VoiceEvent::Final(trimmed)
                                };
                                if tx.send(msg).is_err() {
                                    let _ = grammar.SetDictationState(SPRS_INACTIVE);
                                    return Ok(());
                                }
                            }
                        }
                    } else if (kind == SPET_LPARAM_IS_POINTER.0 || kind == SPET_LPARAM_IS_STRING.0)
                        && !ptr.is_null()
                    {
                        CoTaskMemFree(Some(ptr));
                    }
                    if id == SPEI_END_SR_STREAM.0 {
                        let _ = grammar.SetDictationState(SPRS_INACTIVE);
                        return Ok(());
                    }
                }
            }
            let _ = grammar.SetDictationState(SPRS_INACTIVE);
            Ok(())
        }
    }
}

impl Drop for VoiceListener {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waiting_on_a_speaker_that_cannot_speak_returns_at_once() {
        let t = std::time::Instant::now();
        SpeakerHandle::disabled().speak_and_wait("Opened Notepad", Duration::from_secs(5));
        assert!(t.elapsed() < Duration::from_millis(100));
    }

    #[test]
    fn cleans_tool_calls_and_markdown_for_speech() {
        let raw = "Sure! <tool_call>{\"name\":\"computer_use\"}</tool_call> **Opened** `YouTube`.\n```json\n{}\n```";
        assert_eq!(clean_for_speech(raw), "Sure! Opened YouTube.");
    }
}

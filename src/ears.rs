//! Hearing: a child process (`ears.py`, Whisper through faster-whisper, on this PC) turns the
//! microphone into sentences, and [`Attention`] decides which of them were said to Clippy.
//!
//! Until 0.24.0 this was the recognizer Windows ships (SAPI 5.4) and every sentence in the room
//! was a command. It got 16 of 50 cleanly spoken commands right ("open youtube" came back as
//! "up in you too"), and whatever it made of them was carried out.

use std::io::{BufRead, BufReader, Read};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const SCRIPT: &str = include_str!("ears.py");
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
/// Speech models looked for, best first.
const MODELS: &[&str] = &["faster-whisper-small.en", "faster-whisper-base.en"];

#[derive(Clone, Debug)]
pub enum VoiceEvent {
    Ready,
    Final(String),
    Error(String),
}

/// Listens until dropped.
pub struct VoiceListener {
    stop: Arc<AtomicBool>,
    child: Arc<Mutex<Option<Child>>>,
    thread: Option<JoinHandle<()>>,
}

impl VoiceListener {
    pub fn start(tx: mpsc::Sender<VoiceEvent>) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let child = Arc::new(Mutex::new(None));
        let (stop2, child2) = (stop.clone(), child.clone());
        let thread = std::thread::Builder::new()
            .name("clappy-ears".into())
            .spawn(move || {
                if let Err(why) = listen(&stop2, &child2, &tx)
                    && !stop2.load(Ordering::Acquire)
                {
                    let _ = tx.send(VoiceEvent::Error(why));
                }
            })
            .ok();
        Self { stop, child, thread }
    }
}

impl Drop for VoiceListener {
    fn drop(&mut self) {
        // Under the lock: the child is either here to be ended or will not be started.
        if let Ok(mut c) = self.child.lock() {
            self.stop.store(true, Ordering::Release);
            if let Some(c) = c.as_mut() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn listen(stop: &AtomicBool, slot: &Mutex<Option<Child>>, tx: &mpsc::Sender<VoiceEvent>) -> Result<(), String> {
    let model = speech_model().ok_or("No speech model (see \"Talking to it\" in the README)")?;
    let python = python_with_whisper().ok_or("No Python with faster-whisper and sounddevice (see \"Talking to it\" in the README)")?;
    let script = data_dir().ok_or("no %LOCALAPPDATA% folder")?.join("ears.py");
    if std::fs::read_to_string(&script).ok().as_deref() != Some(SCRIPT) {
        std::fs::write(&script, SCRIPT).map_err(|e| format!("can't write {}: {e}", script.display()))?;
    }
    let (out, mut err) = {
        let mut slot = slot.lock().map_err(|_| "the listener broke")?;
        if stop.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut child = Command::new(&python)
            .arg("-I")
            .arg("-u")
            .arg(&script)
            .arg(&model)
            // held open for as long as this program lives: its end ends the child
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .map_err(|e| format!("can't start {}: {e}", python.display()))?;
        let pipes = (child.stdout.take(), child.stderr.take());
        *slot = Some(child);
        match pipes {
            (Some(o), Some(e)) => (o, e),
            _ => return Err("the listener has no output".into()),
        }
    };
    let errors = std::thread::spawn(move || {
        let mut text = String::new();
        let _ = err.read_to_string(&mut text);
        text
    });
    for line in BufReader::new(out).lines().map_while(Result::ok) {
        match event(&line) {
            Some(VoiceEvent::Error(why)) => return Err(why),
            Some(ev) => {
                if tx.send(ev).is_err() {
                    return Ok(());
                }
            }
            None => {}
        }
    }
    let said = errors.join().unwrap_or_default();
    Err(said.lines().last().unwrap_or("the listener ended").to_string())
}

fn event(line: &str) -> Option<VoiceEvent> {
    let v: serde_json::Value = serde_json::from_str(line).ok()?;
    let text = |k: &str| v[k].as_str().map(str::to_string);
    text("heard")
        .map(VoiceEvent::Final)
        .or_else(|| text("error").map(VoiceEvent::Error))
        .or_else(|| text("ready").map(|_| VoiceEvent::Ready))
}

fn data_dir() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA").map(|p| PathBuf::from(p).join("ClippyClappy"))
}

/// The speech model's folder: in `models\`, or where a line of `models\elsewhere.txt` says.
pub fn speech_model() -> Option<PathBuf> {
    let models = data_dir()?.join("models");
    let elsewhere = std::fs::read_to_string(models.join("elsewhere.txt")).unwrap_or_default();
    let listed: Vec<PathBuf> = elsewhere.lines().map(|l| PathBuf::from(l.trim().trim_matches('"'))).filter(|p| p.is_absolute()).collect();
    MODELS.iter().find_map(|name| {
        std::iter::once(models.join(name))
            .chain(listed.iter().filter(|p| p.ends_with(name)).cloned())
            .find(|p| p.join("model.bin").is_file())
    })
}

/// A Python that has what `ears.py` imports. Its folders are looked at, none is started: the
/// `python` of a PC without one opens the Microsoft Store.
pub fn python_with_whisper() -> Option<PathBuf> {
    let mut homes: Vec<PathBuf> = std::env::var_os("CLIPPY_CLAPPY_PYTHON")
        .and_then(|p| Path::new(&p).parent().map(Path::to_path_buf))
        .into_iter()
        .collect();
    homes.extend(std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()).filter(|p| p.is_absolute()));
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        let all = std::fs::read_dir(PathBuf::from(local).join("Programs").join("Python"));
        homes.extend(all.into_iter().flatten().filter_map(Result::ok).map(|e| e.path()));
    }
    homes.into_iter().find_map(|home| {
        let exe = home.join("python.exe");
        let has = |site: PathBuf| site.join("faster_whisper").is_dir() && site.join("sounddevice.py").is_file();
        // beside a Python's own exe, or one folder up from a virtual environment's
        (exe.is_file() && (has(home.join("Lib/site-packages")) || has(home.join("../Lib/site-packages")))).then_some(exe)
    })
}

/// How long after "Clippy" alone the next sentence is the command.
const ATTENTION: Duration = Duration::from_secs(8);

/// What a sentence heard in the room is to Clippy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Said {
    /// Said to somebody else.
    NotToMe,
    /// The name alone: the command is still to come.
    NameOnly,
    Command(String),
}

/// Which of the sentences heard are for Clippy: those that begin or end with its name, the one
/// after its name alone, and "stop".
#[derive(Default)]
pub struct Attention {
    until: Option<Instant>,
}

impl Attention {
    pub fn hear(&mut self, text: &str, now: Instant) -> Said {
        let called = self.until.take().is_some_and(|t| now < t);
        match addressed(text) {
            Some(rest) if rest.is_empty() => {
                self.until = Some(now + ATTENTION);
                Said::NameOnly
            }
            // "Yeah, Clippy." asks for nothing.
            Some(rest) if asks_nothing(&rest) => Said::NotToMe,
            Some(rest) => Said::Command(rest),
            None if called && asks_nothing(text) => Said::NotToMe,
            None if called || crate::reflex::is_stop(text) => Said::Command(text.trim().to_string()),
            None => Said::NotToMe,
        }
    }
}

/// Only the noises people make while they talk.
fn asks_nothing(text: &str) -> bool {
    const NOISES: &[&str] = &[
        "um", "uh", "hm", "hmm", "mm", "ah", "oh", "er", "yeah", "yes", "yep", "no", "nope", "ok", "okay", "so", "and", "like", "well", "wait", "right",
        "sure", "haha", "hahaha", "hahahaha", "wow", "i", "you", "a", "the", "but", "open",
    ];
    text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).all(|w| NOISES.contains(&w.to_lowercase().as_str()))
}

fn is_name(word: &str) -> bool {
    ["clippy", "clippie", "clipy", "clipi", "klippy", "clippies", "clappy"].contains(&word)
}

/// The sentence without Clippy's name when it was said to Clippy ("Hey Clippy, open Edge").
fn addressed(text: &str) -> Option<String> {
    const BEFORE: &[&str] = &["hey", "hi", "hello", "ok", "okay", "yo", "so", "um", "uh", "and", "please", "alright"];
    let edge = |c: char| !c.is_alphanumeric();
    let words: Vec<(usize, &str)> = text
        .split_whitespace()
        .map(|w| (w.as_ptr() as usize - text.as_ptr() as usize, w))
        .filter(|(_, w)| !w.trim_matches(edge).is_empty())
        .collect();
    let bare = |i: usize| words.get(i).map(|(_, w)| w.trim_matches(edge).to_ascii_lowercase()).unwrap_or_default();
    let mut i = 0;
    while BEFORE.contains(&bare(i).as_str()) {
        i += 1;
    }
    if is_name(&bare(i)) {
        while is_name(&bare(i)) {
            i += 1; // "Clippy Clappy", "Clippy, Clippy"
        }
        return Some(words.get(i).map(|(at, _)| text[*at..].trim().to_string()).unwrap_or_default());
    }
    let last = words.len().checked_sub(1).filter(|l| *l > 0 && is_name(&bare(*l)))?;
    Some(text[..words[last].0].trim().trim_end_matches(',').to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_what_is_said_to_clippy_is_a_command() {
        let now = Instant::now();
        let hear = |t: &str| Attention::default().hear(t, now);
        let cmd = |t: &str| Said::Command(t.into());
        assert_eq!(hear("Hey Clippy, open YouTube."), cmd("open YouTube."));
        assert_eq!(hear("Clippy open Edge"), cmd("open Edge"));
        assert_eq!(hear("Okay, Clippy Clappy: scroll down"), cmd("scroll down"));
        assert_eq!(hear("Open YouTube, Clippy."), cmd("Open YouTube"));
        assert_eq!(hear("Stop."), cmd("Stop."));
        for other in ["Yeah, Clippy.", "Um... Clippy, um", "Clippy, okay.", "up in Utica", "Open YouTube.", "I told him Clippy was a paperclip", "", "...", "so anyway"] {
            assert_eq!(hear(other), Said::NotToMe, "{other}");
        }
    }

    #[test]
    fn the_name_alone_waits_for_one_sentence() {
        let (mut a, now) = (Attention::default(), Instant::now());
        assert_eq!(a.hear("Hey Clippy.", now), Said::NameOnly);
        assert_eq!(a.hear("open Notepad", now + Duration::from_secs(3)), Said::Command("open Notepad".into()));
        assert_eq!(a.hear("open Paint", now + Duration::from_secs(4)), Said::NotToMe);
        assert_eq!(a.hear("Clippy", now), Said::NameOnly);
        assert_eq!(a.hear("open Paint", now + Duration::from_secs(9)), Said::NotToMe);
    }

    #[test]
    fn the_listeners_lines_are_read() {
        assert!(matches!(event(r#"{"heard": "open edge", "ms": 400}"#), Some(VoiceEvent::Final(t)) if t == "open edge"));
        assert!(matches!(event(r#"{"error": "no mic"}"#), Some(VoiceEvent::Error(t)) if t == "no mic"));
        assert!(matches!(event(r#"{"ready": "USB mic"}"#), Some(VoiceEvent::Ready)));
        assert!(event("a warning from a library").is_none());
    }
}

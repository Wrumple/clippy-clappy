//! `--hunt`: Clippy Clappy tests a program by using it. It starts a copy on a hidden desktop,
//! works through every screen and control, keeps what breaks a rule ([`check`]) and shows it a
//! second time from a fresh start, sends an agent a prompt for each such bug, goes on testing
//! while the agent works, builds what it changed and does the steps again. A fix counts when the
//! bug is gone then.
//!
//! Nothing here uses the pointer or the keyboard: controls are worked through UI Automation and
//! messages to the program's own windows, on a desktop that is not the user's.

pub mod app;
pub mod book;
pub mod check;
pub mod fix;
pub mod judge;
pub mod see;
pub mod step;

use crate::capture::{WicEncoder, grab_window_print};
use crate::controls::Kind;
use app::{App, Launch, answers};
use book::{Book, Bug, State};
use check::{After, Beside, Found, Rule};
use fix::{Tree, Work};
use judge::Judge;
use see::{Seen, Thing, Try, differs, pairs, risky, short, slot_of, tries};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};
use step::{Expect, Step, Target};

/// Times an agent may try one bug.
const TRIES: u32 = 3;
/// What a hunt ends with that makes room for others.
const MAKES_ROOM: &str = "it makes room";
/// Questions to Claude in one hunt.
const QUESTIONS: u32 = 150;

/// What to test, from a JSON file, or a program's path alone.
#[derive(Clone, Debug, Default)]
pub struct Spec {
    pub name: String,
    pub about: String,
    pub repo: Option<PathBuf>,
    /// The program's folder in the repo.
    pub folder: String,
    pub build: Vec<String>,
    /// The program, from its folder; or a full path when there is no repo.
    pub run: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    /// Controls to leave alone, by a part of their name or id.
    pub avoid: Vec<String>,
    /// Controls to use whatever they are called, by their whole name or id.
    pub allow: Vec<String>,
    /// Files its folders start with.
    pub seed: Option<PathBuf>,
    /// It may write to the user's real settings folder (it has none of the user's in it).
    pub real_data: bool,
    /// It draws its window with a web view.
    pub web_view: bool,
}

impl Spec {
    pub fn read(what: &str) -> Result<Self, String> {
        let path = std::path::absolute(what).map_err(|e| e.to_string())?;
        if !what.to_lowercase().ends_with(".json") {
            if !path.is_file() {
                return Err(format!("no program at {}", path.display()));
            }
            let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            return Ok(Self { name, run: path.to_string_lossy().into_owned(), ..Self::default() });
        }
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let v: Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_json(&v, path.parent().unwrap_or(Path::new(".")))
    }

    fn from_json(v: &Value, beside: &Path) -> Result<Self, String> {
        const KNOWN: [&str; 14] = ["name", "about", "repo", "folder", "build", "run", "args", "env", "avoid", "allow", "seed", "real_data", "web_view", "agent"];
        let all = v.as_object().ok_or("the file has to hold a JSON object")?;
        if let Some(k) = all.keys().find(|k| !KNOWN.contains(&k.as_str())) {
            return Err(format!("unknown setting {k:?} (known: {})", KNOWN.join(", ")));
        }
        let text = |k: &str| v[k].as_str().unwrap_or_default().to_string();
        let texts = |k: &str| -> Result<Vec<String>, String> {
            match &v[k] {
                Value::Null => Ok(Vec::new()),
                Value::Array(a) if a.iter().all(Value::is_string) => Ok(a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect()),
                _ => Err(format!("{k:?} has to be a list of texts")),
            }
        };
        let place = |k: &str| v[k].as_str().map(|p| beside.join(p));
        let out = Self {
            name: text("name"),
            about: text("about"),
            repo: place("repo"),
            folder: text("folder"),
            build: texts("build")?,
            run: text("run"),
            args: texts("args")?,
            env: v["env"].as_object().map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string())).collect()).unwrap_or_default(),
            avoid: texts("avoid")?,
            allow: texts("allow")?,
            seed: place("seed"),
            real_data: v["real_data"].as_bool().unwrap_or(false),
            web_view: v["web_view"].as_bool().unwrap_or(false),
        };
        if out.name.is_empty() || !out.name.chars().all(|c| c.is_alphanumeric() || "-_ .".contains(c)) || out.name.starts_with('.') {
            return Err("\"name\" has to be a plain name: letters, digits, - and _".into());
        }
        if out.run.is_empty() {
            return Err("\"run\" has to name the program".into());
        }
        Ok(out)
    }

    /// A name for folders and branches.
    fn slug(&self) -> String {
        self.name.to_lowercase().replace([' ', '.'], "-")
    }

    fn says(list: &[String], t: &Thing, whole: bool) -> bool {
        let (name, id) = (t.name.to_lowercase(), t.id.to_lowercase());
        list.iter().map(|w| w.to_lowercase()).any(|w| if whole { name == w || id == w } else { !w.is_empty() && (name.contains(&w) || id.contains(&w)) })
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    pub minutes: u64,
    /// Times everything is tried again on a new build.
    pub passes: u64,
    /// Prompts sent at most.
    pub prompts: u64,
    pub fix: bool,
    pub judge: bool,
    /// Do nothing while this file exists.
    pub pause_while: Option<PathBuf>,
    /// End when that file has been there for this long; and at the end of the time leave an
    /// agent's answer for the next hunt to build and try. For a PC that is shared.
    pub yield_after: Option<Duration>,
    pub dir: Option<PathBuf>,
    /// Forget what earlier hunts of it found.
    pub fresh: bool,
    pub model: Option<String>,
    pub agent: String,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            minutes: 30,
            passes: 4,
            prompts: 12,
            fix: true,
            judge: true,
            pause_while: None,
            yield_after: None,
            dir: None,
            fresh: false,
            model: None,
            agent: crate::providers::claude_cli::DEFAULT_MODEL.into(),
        }
    }
}

fn folder_of(spec: &Spec, opt: &Options) -> Result<PathBuf, String> {
    let base = match &opt.dir {
        Some(d) => std::path::absolute(d).map_err(|e| e.to_string())?,
        None => PathBuf::from(std::env::var_os("LOCALAPPDATA").ok_or("no %LOCALAPPDATA%")?).join("ClippyClappy").join("hunts"),
    };
    Ok(base.join(spec.slug()))
}

/// `--hunt`. The first call starts the same command on a hidden desktop; that one does the work.
pub fn run(what: &str, opt: &Options, args: &[String]) -> Result<(), String> {
    let spec = Spec::read(what)?;
    let dir = folder_of(&spec, opt)?;
    if std::env::var_os(app::PARENT).is_none() {
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        if app::runs(&dir.join(RESTING)) {
            return Err("the last hunt of it still waits for its agent's answer".into());
        }
        let _ = std::fs::remove_file(dir.join("STOP"));
        println!("Testing {} on a desktop of its own. Report: {}", spec.name, dir.join("report.md").display());
        return match app::on_hidden_desktop(args)? {
            0 => Ok(()),
            code => Err(format!("the hunt ended with code {code}")),
        };
    }
    app::no_crash_boxes();
    let mut hunt = match Hunt::new(spec, opt.clone(), dir) {
        Err(e) if e == MAKES_ROOM => return Ok(()),
        made => made?,
    };
    let done = match hunt.go() {
        Err(e) if e == MAKES_ROOM => hunt.leave_answer(),
        other => other,
    };
    hunt.finish();
    done
}

/// Holds the hunt's process id while it only waits for an agent: the program under test is closed
/// and nothing is built, so whoever shares the PC can go on.
const RESTING: &str = "RESTING";

/// `--hunt-stop`: the hunt ends after the step it is at, and keeps what it knows.
pub fn stop(what: &str, opt: &Options) -> Result<(), String> {
    let dir = folder_of(&Spec::read(what)?, opt)?;
    std::fs::write(dir.join("STOP"), "").map_err(|e| format!("no hunt in {}: {e}", dir.display()))?;
    println!("Stopping.");
    Ok(())
}

/// Why a run of steps did not show the bug.
enum Replay {
    Shown(Box<Proof>),
    Gone,
    CantDo(String),
}

struct Proof {
    steps: Vec<Step>,
    found: Found,
    tree: String,
    trace: String,
}

struct Acted {
    after: After,
    found: Vec<Found>,
    changed: bool,
}

struct Hunt {
    spec: Spec,
    opt: Options,
    dir: PathBuf,
    book: Book,
    judge: Option<Judge>,
    tree: Option<Tree>,
    exe: PathBuf,
    app: Option<App>,
    /// The program as it is now, and which screen that is.
    now: Seen,
    at: Option<usize>,
    /// Everything done since the last fresh start.
    trail: Vec<Step>,
    typed: Vec<String>,
    refused: Option<Target>,
    saves: usize,
    work: Option<Work>,
    /// A bug whose fix did not hold, with what was seen: its agent goes first.
    again: Option<(usize, String)>,
    began: Instant,
    paused: Duration,
    kept_seconds: u64,
    log: Option<std::fs::File>,
    dice: u64,
    /// The user's real settings folders for a program of this name, as they were.
    real: Vec<(PathBuf, Option<SystemTime>)>,
    prompts_before: u64,
    /// Windows Claude is looking at, with the steps that led there.
    asked: Vec<Asked>,
    /// What is being tried: tried again by the next hunt when this one ends in the middle.
    trying: Option<(usize, String)>,
    /// An agent's answer the last hunt had no time for.
    answered: Option<(usize, String)>,
}

struct Asked {
    answer: std::sync::mpsc::Receiver<Vec<judge::Doubt>>,
    ways: Vec<Vec<Step>>,
    after: Seen,
    /// The screen and the thing tried there.
    of: Option<(usize, String)>,
}

/// How long after the first window a second one of the same double click may come.
fn second_window(first_took: Duration) -> Duration {
    (first_took * 3 / 2 + Duration::from_millis(800)).min(Duration::from_secs(10))
}

fn newest(dir: &Path, deep: u32) -> Option<SystemTime> {
    let own = std::fs::metadata(dir).ok()?.modified().ok();
    let inside = std::fs::read_dir(dir).ok()?.flatten().take(400).filter_map(|e| {
        let m = e.metadata().ok()?;
        if m.is_dir() && deep > 0 { newest(&e.path(), deep - 1) } else { m.modified().ok() }
    });
    own.into_iter().chain(inside).max()
}

/// Every file in a folder, with its size: whether something was written.
fn files_in(dir: &Path, out: &mut BTreeMap<PathBuf, u64>) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten().take(3_000) {
        match e.metadata() {
            Ok(m) if m.is_dir() => files_in(&e.path(), out),
            Ok(m) if e.file_name() != "written.txt" => {
                out.insert(e.path(), m.len());
            }
            _ => {}
        }
    }
}

impl Hunt {
    fn new(spec: Spec, opt: Options, dir: PathBuf) -> Result<Self, String> {
        if opt.fresh {
            let _ = std::fs::remove_file(dir.join("state.json"));
            let _ = std::fs::remove_dir_all(dir.join("bugs"));
        }
        let log = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("log.txt")).ok();
        let book = Book::load(&dir);
        let judge = opt.judge.then(|| Judge::new(opt.model.as_deref(), &spec.name, &spec.about));
        let stem = Path::new(&spec.run).file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let real = ["APPDATA", "LOCALAPPDATA"]
            .iter()
            .filter_map(|k| std::env::var_os(k).map(PathBuf::from))
            .flat_map(|base| [stem.clone(), spec.name.clone()].map(|n| base.join(n)))
            .map(|p| (p.clone(), newest(&p, 2)))
            .collect();
        let (kept_seconds, prompts_before) = (book.counts.seconds, book.counts.prompts);
        let mut out = Self {
            exe: PathBuf::from(&spec.run),
            spec,
            opt,
            dir,
            book,
            judge,
            tree: None,
            app: None,
            now: Seen::default(),
            at: None,
            trail: Vec::new(),
            typed: Vec::new(),
            refused: None,
            saves: 0,
            work: None,
            again: None,
            began: Instant::now(),
            paused: Duration::ZERO,
            kept_seconds,
            log,
            dice: 0x9E37_79B9_7F4A_7C15 ^ u64::from(std::process::id()),
            real,
            prompts_before,
            asked: Vec::new(),
            trying: None,
            answered: None,
        };
        out.prepare()?;
        Ok(out)
    }

    fn say(&mut self, text: &str) {
        println!("{text}");
        if let Some(f) = &mut self.log {
            let _ = writeln!(f, "{:>5}s {text}", self.began.elapsed().as_secs());
        }
    }

    /// The first build: of the last commit of the hunt's branch, never of the checkout itself.
    fn prepare(&mut self) -> Result<(), String> {
        let Some(repo) = self.spec.repo.clone() else {
            self.book.take_back(None);
            return Ok(());
        };
        self.hold()?;
        let tree = Tree::open(&repo, &self.spec.folder, &self.spec.slug(), &self.dir.join("work"))?;
        let to = self.build_folder(self.book.build);
        let built = to.join(&self.spec.run);
        let ready = built.is_file() && std::fs::read_to_string(to.with_extension("commit")).is_ok_and(|c| c == tree.head().unwrap_or_default());
        self.answered = (0..self.book.bugs.len()).filter(|&i| ready && self.opt.fix && self.book.bugs[i].state == State::Sent).find_map(|i| {
            let answer = std::fs::read_to_string(self.bug_folder(i).join(format!("answer-{}.md", self.book.bugs[i].sent))).ok()?;
            Some((i, answer))
        });
        self.book.take_back(self.answered.as_ref().map(|a| a.0));
        // What an agent had half done when the last hunt ended.
        if self.answered.is_none() && !tree.changed()?.is_empty() {
            tree.undo()?;
        }
        if ready {
            self.exe = built;
        } else {
            self.say("Building it.");
            self.exe = tree.build(&self.spec.build, &self.spec.run, &to)?;
            std::fs::write(to.with_extension("commit"), tree.head()?).map_err(|e| e.to_string())?;
        }
        self.tree = Some(tree);
        Ok(())
    }

    fn build_folder(&self, n: usize) -> PathBuf {
        self.dir.join("builds").join(n.to_string())
    }

    /// Waits while the pause file is there, or ends the hunt over it.
    fn hold(&mut self) -> Result<(), String> {
        let Some(file) = self.opt.pause_while.clone() else { return Ok(()) };
        if !file.exists() {
            return Ok(());
        }
        let t = Instant::now();
        self.say("Paused.");
        while file.exists() && !self.told_to_stop() {
            if self.opt.yield_after.is_some_and(|most| t.elapsed() > most) {
                self.app = None;
                self.say("Ended to make room. The next hunt goes on from here.");
                return Err(MAKES_ROOM.into());
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        self.paused += t.elapsed();
        self.say("Going on.");
        Ok(())
    }

    fn asked_to_pause(&self) -> bool {
        self.opt.pause_while.as_ref().is_some_and(|f| f.exists())
    }

    fn told_to_stop(&self) -> bool {
        self.dir.join("STOP").exists() || app::left_alone()
    }

    fn over(&self) -> bool {
        self.told_to_stop() || self.began.elapsed().saturating_sub(self.paused) > Duration::from_secs(self.opt.minutes * 60)
    }

    fn data(&self) -> PathBuf {
        self.dir.join("data")
    }

    /// Starts it with fresh settings (or those it `keep`s), and waits for its window.
    fn start(&mut self, keep: bool) -> Result<After, String> {
        self.hold()?;
        // One that would not end stays until the next one had its chance to open.
        let old = if keep { self.app.take() } else { None };
        self.app = None;
        let data = self.data();
        if !keep {
            for _ in 0..20 {
                if std::fs::remove_dir_all(&data).is_ok() || !data.exists() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(150));
            }
            self.trail.clear();
            self.typed.clear();
            if let Some(seed) = &self.spec.seed {
                copy(seed, &data).map_err(|e| format!("{}: {e}", seed.display()))?;
            }
        }
        let put = |s: &String| s.replace("{data}", &data.to_string_lossy());
        let launch = Launch {
            exe: self.exe.clone(),
            args: self.spec.args.iter().map(put).collect(),
            cwd: self.exe.parent().unwrap_or(Path::new(".")).to_path_buf(),
            env: self.spec.env.iter().map(|(k, v)| (k.clone(), put(v))).collect(),
            data: data.clone(),
            web_view: self.spec.web_view,
        };
        self.book.counts.starts += 1;
        let first = self.book.counts.starts == 1;
        let mut app = App::start(&launch)?;
        if first && !app.walled && !self.spec.web_view {
            self.say("Note: Windows would not wall it off from the clipboard here; controls about the clipboard are left alone.");
        }
        let end = Instant::now() + Duration::from_secs(40);
        let mut last: Option<Seen> = None;
        let seen = loop {
            if let Some(code) = app.ended() {
                let crash = app.crash(code);
                self.now = Seen::default();
                return Ok(if code == 0 { After::Ended } else { After::Crashed(crash) });
            }
            let seen = Seen::new(&app);
            // The frame is there first; what a web view shows comes later.
            let bare = end - Instant::now().min(end) > Duration::from_secs(32) && seen.is_bare();
            if seen.front.is_some() && !seen.things.is_empty() && !bare {
                if last.as_ref().is_some_and(|l| l.keys() == seen.keys()) {
                    break seen;
                }
                last = Some(seen);
            }
            if Instant::now() > end {
                return match last {
                    Some(_) => Err("its window never settled".into()),
                    None => {
                        self.now = Seen::default();
                        Ok(After::Missing("no window with controls came up within 40 seconds".into()))
                    }
                };
            }
            std::thread::sleep(Duration::from_millis(200));
        };
        drop(old);
        self.now = seen.clone();
        self.app = Some(app);
        self.watch_real_folders()?;
        Ok(After::Seen(Box::new(seen)))
    }

    /// The user's own settings are not the hunt's to write.
    fn watch_real_folders(&self) -> Result<(), String> {
        if self.spec.real_data {
            return Ok(());
        }
        match self.real.iter().find(|(p, was)| newest(p, 2) != *was) {
            Some((p, _)) => Err(format!(
                "stopped: {} changed while the test ran. The program writes to the real settings folder (or your own copy of it is open). Give it another folder with \"env\" or \"args\", or say \"real_data\": true.",
                p.display()
            )),
            None => Ok(()),
        }
    }

    /// Learns which places of the window change with nobody touching it.
    fn rest(&mut self, time: Duration) {
        let end = Instant::now() + time;
        let mut last = self.now.clone();
        while Instant::now() < end {
            std::thread::sleep(Duration::from_millis(350));
            let Some(app) = &self.app else { return };
            let seen = Seen::new(app);
            if seen.window_key() != last.window_key() {
                break;
            }
            for (slot, ..) in differs(&last, &seen, &self.book.restless) {
                self.book.restless.insert(slot_of(&slot).to_string());
            }
            last = seen;
        }
        self.now = last;
    }

    /// Reads it: gone, hung or the window as it is.
    fn look(&mut self) -> After {
        let Some(app) = &mut self.app else { return After::Missing("the program is not running".into()) };
        if let Some(code) = app.ended() {
            let crash = app.crash(code);
            self.app = None;
            return if code == 0 { After::Ended } else { After::Crashed(crash) };
        }
        let front: Vec<isize> = app.windows().iter().filter(|w| w.captioned).map(|w| w.hwnd).collect();
        for h in front {
            let t = Instant::now();
            if !answers(h, Duration::from_secs(8)) {
                return After::Hung(t.elapsed().as_secs());
            }
        }
        After::Seen(Box::new(Seen::new(app)))
    }

    /// One control pressed: found, allowed, on screen, in a window that takes input.
    /// `by_name`: it is told to press itself, where a click did nothing.
    fn press(&self, t: &Target, by_name: bool) -> Result<(), String> {
        let (thing, live) = self.now.find(t).ok_or_else(|| format!("{} is not there", t.called()))?;
        if self.reason_to_leave(thing, live).is_some() {
            return Err(format!("{} is left alone", t.called()));
        }
        if !thing.enabled {
            return Err(format!("{} is greyed out", t.called()));
        }
        let front = self.now.front.as_ref().ok_or("no window in front")?;
        if !unsafe { windows::Win32::UI::Input::KeyboardAndMouse::IsWindowEnabled(windows::Win32::Foundation::HWND(front.hwnd as *mut _)) }.as_bool() {
            return Err("its window waits for another one".into());
        }
        let mut c = live.clone();
        if !thing.visible {
            c.scroll_into_view();
            c.refresh();
        }
        let (x, y) = c.center();
        // A menu lies outside its window; anything else that does is out of a person's reach.
        if !c.visible || (thing.kind != Kind::MenuItem && !front.rect.contains(x, y)) {
            return Err(format!("{} can't be seen", t.called()));
        }
        // A click as a person's where the control takes one. Asked to press itself, a classic
        // button does it inside the question, and what goes wrong there is swallowed.
        let clicks = !by_name && matches!(thing.kind, Kind::Button | Kind::Check | Kind::Radio);
        if (clicks && c.post_click(front.hwnd, 1)) || c.press() { Ok(()) } else { Err(format!("{} offers no way to press it", t.called())) }
    }

    /// Why a control is not to be touched, whatever Claude says. A name in "allow" is the
    /// user's word for it.
    fn reason_to_leave(&self, t: &Thing, live: &crate::controls::Control) -> Option<String> {
        if Spec::says(&self.spec.avoid, t, false) {
            return Some("in \"avoid\"".into());
        }
        if Spec::says(&self.spec.allow, t, true) {
            return None;
        }
        if t.kind == Kind::Text || t.kind == Kind::Combo {
            return None;
        }
        risky(&format!("{} {} {}", t.name, t.id, live.help())).map(str::to_string)
    }

    /// Does a step and reads what came of it.
    fn act(&mut self, step: &Step) -> Result<Acted, String> {
        self.hold()?;
        self.book.counts.steps += 1;
        let before = self.now.clone();
        let missing = |why: String| Ok(Acted { after: After::Missing(why), found: Vec::new(), changed: false });
        let mut files = BTreeMap::new();
        files_in(&self.data(), &mut files);
        let helpers: HashSet<u32> = self.app.iter().flat_map(|a| a.others()).map(|o| o.0).collect();
        let picture = |s: &Seen| s.front.as_ref().and_then(|w| grab_window_print(windows::Win32::Foundation::HWND(w.hwnd as *mut _)).ok()).map(|p| p.0.px);
        let acts = matches!(step, Step::Press(t) if matches!(t.kind, Kind::Button | Kind::Link | Kind::MenuItem));
        let still = if acts {
            let one = picture(&before);
            std::thread::sleep(Duration::from_millis(120));
            (one == picture(&before)).then_some(one).flatten()
        } else {
            None
        };
        let mut found = Vec::new();
        let mut beside = Beside::default();
        let mut saved_to = None;
        let mut refused = None;
        self.trail.push(step.clone());
        match step {
            Step::Press(t) => {
                if let Err(why) = self.press(t, false) {
                    return missing(why);
                }
            }
            Step::Twice(t) => {
                if let Err(why) = self.press(t, false) {
                    return missing(why);
                }
                // The second click of a double click comes about this long after the first. It
                // lands only where the first one left the window free to take it.
                std::thread::sleep(Duration::from_millis(130));
                let same = self.app.as_ref().map(|a| a.windows()).unwrap_or_default();
                if before.front.as_ref().is_some_and(|f| same.iter().any(|w| w.hwnd == f.hwnd && w.enabled)) {
                    let _ = self.press(t, false);
                }
            }
            Step::Type(t, text) => {
                let Some((thing, live)) = self.now.find(t) else { return missing(format!("{} is not there", t.called())) };
                if !thing.enabled || !live.editable() {
                    return missing(format!("{} can't be edited", t.called()));
                }
                if Spec::says(&self.spec.avoid, thing, false) {
                    return missing(format!("{} is left alone", t.called()));
                }
                self.typed.push(text.clone());
                if !live.set_text(text) {
                    refused = Some(t.clone());
                    // One box, a word and then a number: neither stayed in it.
                    if text == "12" && self.refused.as_ref() == Some(t) {
                        found.extend(check::takes_nothing(step, &before));
                    }
                }
            }
            Step::Pick(t, n) => {
                let Some((thing, live)) = self.now.find(t) else { return missing(format!("{} is not there", t.called())) };
                if !thing.enabled || Spec::says(&self.spec.avoid, thing, false) {
                    return missing(format!("{} can't be used", t.called()));
                }
                if live.combo_items().is_some_and(|all| all.len() > *n) {
                    live.combo_pick(*n);
                } else {
                    live.expand();
                    std::thread::sleep(Duration::from_millis(250));
                    let open = self.app.as_ref().map(Seen::new).unwrap_or_default();
                    let rows: Vec<usize> = (0..open.things.len()).filter(|&i| open.things[i].kind == Kind::ListItem && open.things[i].visible).collect();
                    let picked = rows.get(*n).and_then(|&i| open.live(i)).is_some_and(|c| c.press());
                    live.collapse();
                    if !picked {
                        return missing(format!("{} has no choice {}", t.called(), n + 1));
                    }
                }
            }
            Step::Esc => self.key_esc(),
            Step::Small => {
                if let Some(w) = &before.front {
                    self.make_small(w.hwnd);
                }
            }
            Step::File(save) => match self.file(*save) {
                Ok(to) => saved_to = to,
                Err(why) => return missing(why),
            },
            Step::Restart => return self.restart(),
            Step::Expect(e) => {
                let end = Instant::now() + Duration::from_secs(4);
                loop {
                    // The moment before counts as well.
                    if matches!(e, Expect::NoText(_))
                        && let Some(bad) = check::unmet(e, &before)
                    {
                        return Ok(Acted { after: After::Seen(Box::new(before)), found: vec![bad], changed: false });
                    }
                    match self.look() {
                        After::Seen(s) => {
                            self.now = *s;
                            let bad = check::unmet(e, &self.now);
                            // What must not be said must not be said at any moment; what has to
                            // come is given the time to.
                            if bad.is_none() == !matches!(e, Expect::NoText(_)) || Instant::now() > end {
                                found.extend(bad);
                                return Ok(Acted { after: After::Seen(Box::new(self.now.clone())), found, changed: false });
                            }
                        }
                        After::Crashed(c) => return Ok(Acted { found: vec![check::crash(step, &c)], after: After::Crashed(c), changed: true }),
                        other => return Ok(Acted { after: other, found, changed: false }),
                    }
                    std::thread::sleep(Duration::from_millis(250));
                }
            }
        }
        self.refused = refused;
        // What came of it: until the window has changed and stands still again, or nothing has
        // happened for a while. A helper it started (a script it asks) gets the time it needs.
        let mut t = Instant::now();
        let mut again = matches!(step, Step::Press(p) if p.kind != Kind::MenuItem);
        let mut last: Option<Seen> = None;
        let tops = |s: &Seen| s.windows.iter().map(|w| w.hwnd).collect::<Vec<_>>();
        let (mut open, mut opened) = (tops(&before), t);
        let (after, changed) = loop {
            std::thread::sleep(Duration::from_millis(110));
            let seen = match self.look() {
                After::Seen(s) => *s,
                After::Crashed(c) => return Ok(Acted { found: vec![check::crash(step, &c)], after: After::Crashed(c), changed: true }),
                After::Hung(s) => {
                    self.app = None;
                    return Ok(Acted { found: vec![check::hang(step, s)], after: After::Hung(s), changed: true });
                }
                other => return Ok(Acted { after: other, found, changed: true }),
            };
            let busy = self.app.iter().flat_map(|a| a.others()).any(|o| !helpers.contains(&o.0));
            beside.started |= busy;
            let changed = !differs(&before, &seen, &self.book.restless).is_empty();
            // A window that has only just opened shows nothing yet.
            let empty = seen.front.is_some() && seen.things.is_empty() && seen.labels.is_empty() && t.elapsed() < Duration::from_secs(6);
            let stands = !empty && last.as_ref().is_some_and(|l| differs(l, &seen, &self.book.restless).is_empty());
            let waited = t.elapsed();
            if tops(&seen) != open {
                (open, opened) = (tops(&seen), Instant::now());
            }
            // The second of two clicks may still be on its way to a second window. A program that
            // asks for something before it opens one does so twice, one after the other: the wait
            // for the second is as long again as the first took.
            let twice = matches!(step, Step::Twice(_));
            let quiet = Duration::from_millis(if twice { 2_200 } else { 330 });
            let stands = stands && (!twice || opened == t || opened.elapsed() > second_window(opened - t));
            if stands && ((changed && !busy && waited > quiet) || (!changed && !busy && waited > Duration::from_millis(2_500)) || waited > Duration::from_secs(20)) {
                // Nothing came of a click: before it is called dead it is told to press itself.
                if !changed
                    && std::mem::take(&mut again)
                    && let Step::Press(p) = step
                    && self.press(p, true).is_ok()
                {
                    (t, last) = (Instant::now(), None);
                    continue;
                }
                break (seen, changed);
            }
            if waited > Duration::from_secs(25) {
                break (seen, changed);
            }
            last = Some(seen);
        };
        // A program it opened that stays is none of the hunt's: ended, and its control left alone.
        let stayed: Vec<(u32, String)> = self.app.iter().flat_map(|a| a.others()).filter(|o| !helpers.contains(&o.0)).collect();
        if let (Some((pid, name)), Step::Press(t)) = (stayed.first(), step) {
            end_process(*pid);
            if let Some(i) = self.at {
                let key = before.find(t).map(|(x, _)| x.key()).unwrap_or_default();
                self.book.screens[i].held.insert(key, format!("it starts {name}"));
            }
        }
        let mut now_files = BTreeMap::new();
        files_in(&self.data(), &mut now_files);
        beside.files = now_files != files;
        // Where something ticks by itself, another picture says nothing.
        let ticks = after.state().keys().any(|k| self.book.restless.contains(slot_of(k)));
        beside.picture = !changed && !ticks && still.is_some() && still != picture(&after);
        if let Some(to) = saved_to {
            let there = || std::fs::read_dir(&to).is_ok_and(|d| d.flatten().any(|e| e.metadata().is_ok_and(|m| m.len() > 0)));
            let end = Instant::now() + Duration::from_secs(4);
            let closed = !after.files && !after.is_message();
            while closed && !there() && Instant::now() < end {
                std::thread::sleep(Duration::from_millis(150));
            }
            beside.unsaved = closed && !there();
        }
        found.extend(check::moved(step, &before, &after, beside, &self.book.restless));
        // One that did something before is not dead: it says again what it says already.
        if let (Step::Press(p), Some(i)) = (step, self.at)
            && let Some((x, _)) = before.find(p)
        {
            if changed {
                self.book.screens[i].alive.insert(x.key());
            } else if self.book.screens[i].alive.contains(&x.key()) {
                found.retain(|f| f.rule != Rule::Dead);
            }
        }
        found.extend(check::standing(&after, &self.typed));
        found.extend(check::standing_live(&after));
        self.now = after.clone();
        Ok(Acted { after: After::Seen(Box::new(after)), found, changed })
    }

    fn key_esc(&self) {
        use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
        use windows::Win32::UI::WindowsAndMessaging::{GUITHREADINFO, GetGUIThreadInfo, GetWindowThreadProcessId, PostMessageW, WM_KEYDOWN, WM_KEYUP};
        let Some(w) = &self.now.front else { return };
        let h = HWND(w.hwnd as *mut _);
        let mut gi = GUITHREADINFO { cbSize: size_of::<GUITHREADINFO>() as u32, ..Default::default() };
        unsafe {
            let _ = GetGUIThreadInfo(GetWindowThreadProcessId(h, None), &mut gi);
            let to = if gi.hwndFocus.0.is_null() { h } else { gi.hwndFocus };
            let _ = PostMessageW(Some(to), WM_KEYDOWN, WPARAM(0x1B), LPARAM(0x0001_0001));
            let _ = PostMessageW(Some(to), WM_KEYUP, WPARAM(0x1B), LPARAM(0xC001_0001));
        }
    }

    /// As small as its program lets it be; where the program sets no limit, a small laptop's worth.
    fn make_small(&self, hwnd: isize) {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::UI::WindowsAndMessaging::{GWL_STYLE, GetWindowLongW, GetWindowRect, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOZORDER, SetWindowPos, WS_THICKFRAME};
        let h = HWND(hwnd as *mut _);
        unsafe {
            if GetWindowLongW(h, GWL_STYLE) as u32 & WS_THICKFRAME.0 == 0 {
                return;
            }
            let size = |w, t| {
                let _ = SetWindowPos(h, None, 0, 0, w, t, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
            };
            size(240, 180);
            let mut r = windows::Win32::Foundation::RECT::default();
            let _ = GetWindowRect(h, &mut r);
            if r.right - r.left <= 260 && r.bottom - r.top <= 200 {
                size(800, 600);
            }
        }
    }

    /// Answers a Windows file window: always with a name in the hunt's own folder.
    fn file(&mut self, save: bool) -> Result<Option<PathBuf>, String> {
        if !self.now.files {
            return Err("no file window is open".into());
        }
        let of = |id: &str| (0..self.now.things.len()).find(|&i| self.now.things[i].kind == Kind::Button && self.now.things[i].id == id).and_then(|i| self.now.live(i));
        if !save {
            return if of("2").is_some_and(|c| c.press()) { Ok(None) } else { Err("it has no Cancel".into()) };
        }
        let at = (0..self.now.things.len()).find(|&i| self.now.things[i].kind == Kind::Text).ok_or("it has no file name")?;
        let files = self.data().join("files");
        let opens = self.now.things.iter().any(|t| t.id == "1" && t.name.to_lowercase().contains("open"));
        let (path, folder) = if opens {
            let mut all = BTreeMap::new();
            files_in(&files, &mut all);
            (all.into_keys().next().ok_or("there is no file to open")?, None)
        } else {
            let offered = self.now.things[at].value.clone().unwrap_or_default();
            let name = offered.rsplit(['\\', '/']).next().map(str::trim).filter(|n| !n.is_empty()).unwrap_or("hunt.txt").to_string();
            self.saves += 1;
            let folder = files.join(self.saves.to_string());
            std::fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
            (folder.join(name), Some(folder))
        };
        let path = path.to_string_lossy().into_owned();
        let held = self.now.live(at).is_some_and(|c| c.set_text(&path) && c.text().as_deref() == Some(path.as_str()));
        if !held {
            return Err("the file name could not be set".into());
        }
        if !of("1").is_some_and(|c| c.press()) {
            return Err("it has no Save".into());
        }
        Ok(folder)
    }

    /// Closes it as a person does and starts it again with what it kept.
    fn restart(&mut self) -> Result<Acted, String> {
        let closed = self.app.as_mut().is_some_and(|a| a.close(Duration::from_secs(8)));
        if !closed && self.app.as_ref().is_some_and(|a| a.windows().iter().any(|w| w.enabled && w.captioned)) {
            return match self.look() {
                After::Seen(s) => {
                    self.now = *s;
                    Ok(Acted { after: After::Missing("it did not close: it asks something, or can't be closed from here".into()), found: Vec::new(), changed: true })
                }
                other => Ok(Acted { after: other, found: Vec::new(), changed: true }),
            };
        }
        let trail = self.trail.clone();
        let after = self.start(true)?;
        self.trail = trail;
        let found = match &after {
            After::Seen(_) => Vec::new(),
            After::Crashed(c) => vec![check::crash(&Step::Restart, c)],
            _ => vec![Found {
                rule: Rule::NoRestart,
                about: "restart".into(),
                title: "It does not start again after it was closed".into(),
                expected: "Its window opens.".into(),
                seen: if closed { "It ended when closed, and no window came at the next start.".into() } else { "A part of it still ran after its window was closed, and no window came at the next start.".into() },
            }],
        };
        Ok(Acted { after, found, changed: true })
    }

    /// Sorts the controls of a screen into those to try and those to leave alone, and lists what
    /// there is to try.
    fn study(&mut self, i: usize) {
        let mut ask: Vec<usize> = Vec::new();
        let more = self.now.more_of_the_same();
        for (n, t) in self.now.things.iter().enumerate().filter(|(n, _)| !more.contains(n)) {
            let key = t.key();
            let Some(live) = self.now.live(n) else { continue };
            let s = &mut self.book.screens[i];
            if s.vetted.contains(&key) || s.held.contains_key(&key) {
                continue;
            }
            let why = if live.is_fitting() || live.closes_window() {
                Some(book::FRAME.to_string())
            } else if matches!(t.kind, Kind::Button | Kind::Link | Kind::MenuItem) && t.name.is_empty() && t.id.is_empty() {
                Some("it has no name, so what it does can't be known".into())
            } else {
                None
            };
            let why = why.or_else(|| {
                let live = self.now.live(n)?;
                self.reason_to_leave(t, live)
            });
            let s = &mut self.book.screens[i];
            let free = matches!(t.kind, Kind::Text | Kind::Combo | Kind::List | Kind::Group) || Spec::says(&self.spec.allow, t, true) || self.now.files || self.judge.is_none();
            // The buttons of a message only answer it, and what they answer was asked before.
            match why {
                Some(why) => {
                    s.held.insert(key, why);
                }
                None if free => {
                    s.vetted.insert(key);
                }
                None => ask.push(n),
            }
        }
        if !ask.is_empty()
            && let Some(judge) = &mut self.judge
        {
            for part in ask.chunks(60) {
                let Some(alone) = judge.leave_alone(&self.now, part) else { continue };
                let s = &mut self.book.screens[i];
                for (n, why) in alone {
                    s.held.insert(self.now.things[n].key(), why);
                }
                for &n in part {
                    let key = self.now.things[n].key();
                    if !s.held.contains_key(&key) {
                        s.vetted.insert(key);
                    }
                }
            }
        }
        let all = self.choices(i);
        self.book.screens[i].todo.extend(all.into_iter().map(|t| t.id));
    }

    /// Everything to try on the screen as it is.
    fn choices(&self, i: usize) -> Vec<Try> {
        let s = &self.book.screens[i];
        let opens: HashSet<String> = s
            .ways
            .iter()
            .filter_map(|(steps, _)| match &steps[..] {
                [Step::Press(p)] => self.now.find(p).map(|(x, _)| format!("twice|{}", x.key())),
                _ => None,
            })
            .collect();
        let held = |t: &Thing| !s.vetted.contains(&t.key()) || s.held.contains_key(&t.key());
        let mut all = tries(&self.now, &held);
        if !self.now.page {
            all.extend(pairs(&self.now, &s.stays, &held));
        }
        // A button that opened a window is pressed twice next: a short hunt gets to it too.
        all.sort_by_key(|t| !opens.contains(&t.id));
        all
    }

    /// Where the program is now. A screen seen for the first time is studied and judged.
    fn arrive(&mut self) {
        if self.now.front.is_none() {
            self.at = None;
            return;
        }
        let (i, new) = self.book.place(&self.now, &self.trail);
        if new {
            let title = short(self.now.title(), 50);
            self.say(&format!("Screen {}: \"{title}\", {} controls", i + 1, self.now.things.len()));
            self.rest(Duration::from_millis(1_400));
        }
        self.at = Some(i);
        let more = self.now.more_of_the_same();
        let s = &self.book.screens[i];
        if new || self.now.things.iter().enumerate().any(|(n, t)| !more.contains(&n) && !s.vetted.contains(&t.key()) && !s.held.contains_key(&t.key())) {
            self.study(i);
        }
    }

    /// A fresh start with everything known about where it opens. False: it does not start.
    fn begin(&mut self) -> Result<bool, String> {
        self.at = None;
        match self.start(false)? {
            After::Seen(_) => {}
            After::Crashed(c) => {
                let mut f = check::crash(&Step::Restart, &c);
                f.title = "It crashes when it is started".into();
                self.keep(f, Vec::new(), String::new(), c.trace, State::Proven);
                return Ok(false);
            }
            After::Missing(why) => return Err(why),
            _ => return Err("it ended by itself right after the start (is another copy of it open?)".into()),
        }
        if self.book.screens.is_empty() && self.now.is_bare() {
            if !self.spec.web_view && self.app.as_ref().is_some_and(App::draws_with_web_view) {
                return Err("it draws with a web view, which shows nothing behind the walls of a test: say \"web_view\": true in its spec".into());
            }
            return Err("its window lists nothing but its frame: it draws its controls itself and does not name them to a screen reader, so there is nothing here to press".into());
        }
        if self.book.counts.starts <= 1 || self.book.screens.is_empty() {
            self.rest(Duration::from_secs(4));
        }
        self.arrive();
        let mut found = check::standing(&self.now, &[]);
        found.extend(check::standing_live(&self.now));
        for f in found {
            if self.over() {
                break;
            }
            self.weigh(f, Vec::new())?;
        }
        Ok(true)
    }

    /// Tries one thing and follows up on what the rules found.
    fn attempt(&mut self, t: &Try) -> Result<(), String> {
        let from = self.at;
        if let Some(i) = from {
            self.book.screens[i].tried.insert(t.id.clone());
            self.book.screens[i].chased = 0;
            self.trying = Some((i, t.id.clone()));
        }
        let route: Vec<Step> = from.map(|i| self.book.screens[i].route.clone()).unwrap_or_default();
        let before = self.now.clone();
        let mut found: Vec<Found> = Vec::new();
        let mut changed = false;
        for step in &t.steps {
            let acted = self.act(step)?;
            changed = acted.changed;
            found.extend(acted.found);
            match acted.after {
                After::Seen(_) => {}
                After::Missing(_) => break,
                _ => {
                    self.app = None;
                    self.now = Seen::default();
                    break;
                }
            }
        }
        let trail = self.trail.clone();
        if self.app.is_some() {
            self.arrive();
            if let (Some(a), Some(b)) = (from, self.at)
                && a != b
            {
                self.book.short_cut(b, a, &t.steps);
            }
            if let (Some(a), Some(b)) = (from, self.at)
                && a != b
                && !self.book.screens[a].ways.iter().any(|(_, to)| *to == b)
            {
                self.book.screens[a].ways.push((t.steps.clone(), b));
            }
            if let (Some(a), [Step::Press(p)]) = (from, &t.steps[..])
                && changed
                && self.at == Some(a)
                && p.kind == Kind::Button
                && let Some((x, _)) = before.find(p)
                && self.book.screens[a].stays.insert(x.key())
            {
                let all = self.choices(a);
                self.book.screens[a].todo.extend(all.into_iter().map(|t| t.id));
            }
        }
        let mut steps = route.clone();
        steps.extend(t.steps.iter().cloned());
        let after = self.now.clone();
        let fresh = found.iter().filter(|f| self.book.known(f).is_none()).count() == 0;
        for f in found {
            // It stays open: the next hunt does it again.
            if self.over() {
                return Ok(());
            }
            if self.book.known(&f).is_none() {
                self.weigh_by(f, vec![steps.clone(), trail.clone()])?;
            } else if let Some(i) = self.book.known(&f) {
                self.book.bugs[i].times += 1;
                if self.book.bugs[i].state == State::Once {
                    self.weigh_by(f, vec![trail.clone()])?;
                }
            }
        }
        // What nobody has a rule for: words that are wrong for what was done.
        // Only where words came or went: a box that holds what was typed says nothing new.
        let words = |s: &Seen| s.labels.iter().filter(|l| !self.book.restless.contains(&see::label_slot(l))).map(|l| l.text.clone()).chain(s.windows.iter().map(|w| w.title.clone())).collect::<Vec<_>>();
        let spoke = fresh && changed && after.front.is_some() && !after.files && !t.id.starts_with("random") && words(&before) != words(&after);
        if spoke
            && let Some(judge) = self.judge.as_mut().filter(|j| j.asked < QUESTIONS && self.asked.len() < 4)
        {
            let did: Vec<String> = t.steps.iter().map(Step::words).collect();
            let answer = judge.doubts(&did.join(" Then: "), &before.tree(), &after.tree());
            self.asked.push(Asked { answer, ways: vec![steps, trail], after, of: self.trying.clone() });
        }
        self.trying = None;
        Ok(())
    }

    /// What Claude found wrong meanwhile: words that are on the window, shown again like any other
    /// find. `wait`: for all that is still being looked at.
    fn hear_doubts(&mut self, wait: bool) -> Result<(), String> {
        let mut i = 0;
        while i < self.asked.len() {
            use std::sync::mpsc::TryRecvError;
            let heard = match self.asked[i].answer.try_recv() {
                Ok(d) => Some(d),
                Err(TryRecvError::Empty) if wait => Some(self.asked[i].answer.recv().unwrap_or_default()),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => Some(Vec::new()),
            };
            let Some(doubts) = heard else {
                i += 1;
                continue;
            };
            let Asked { ways, after, of, .. } = self.asked.remove(i);
            self.trying = of;
            for d in doubts.into_iter().filter(|d| judge::says(&after, &d.quote)) {
                let expect = Step::Expect(Expect::NoText(d.quote.clone()));
                let Step::Expect(e) = &expect else { continue };
                let Some(mut f) = check::unmet(e, &after) else { continue };
                f.title = format!("\"{}\" says \"{}\"", short(after.title(), 40), short(&d.quote, 80));
                f.expected = d.expected;
                f.seen = format!("It says \"{}\". {}", d.quote, d.why);
                if self.book.known(&f).is_none() {
                    let ways = ways.iter().map(|s| s.iter().cloned().chain([expect.clone()]).collect()).collect();
                    self.weigh_by(f, ways)?;
                }
            }
            self.trying = None;
        }
        Ok(())
    }

    fn weigh(&mut self, f: Found, steps: Vec<Step>) -> Result<(), String> {
        if self.book.known(&f).is_some() { Ok(()) } else { self.weigh_by(f, vec![steps]) }
    }

    /// Shows a find a second time from a fresh start, by the shortest of `ways` that does, and
    /// writes it down. The program is started anew after this.
    fn weigh_by(&mut self, f: Found, ways: Vec<Vec<Step>>) -> Result<(), String> {
        if self.book.cries_wolf(&f) {
            return Ok(());
        }
        self.say(&format!("Found: {}", f.title));
        let mut proof = None;
        for way in ways.iter().filter(|w| w.len() <= 40) {
            if let Replay::Shown(p) = self.replay(way, &f.key())? {
                proof = Some(p);
                break;
            }
        }
        let key = f.key();
        let (state, steps, tree, trace) = match &proof {
            Some(p) => (State::Proven, p.steps.clone(), p.tree.clone(), p.trace.clone()),
            None => (State::Once, ways.last().cloned().unwrap_or_default(), String::new(), String::new()),
        };
        self.say(if state == State::Proven { "  shown again from a fresh start" } else { "  did not come again from a fresh start" });
        self.keep(f, steps, tree, trace, state);
        // Whoever fixes it, and every replay after, is spared the steps that do not matter. What is
        // meant to be so is not worth the time.
        let mut cut = Ok(());
        let bug = self.book.bugs.iter().position(|b| b.key() == key && b.state == State::Proven);
        if let (Some(p), Some(i)) = (&mut proof, bug)
            && p.steps.len() > 2
        {
            let steps = p.steps.clone();
            cut = step::fewer(steps, 10, |less| {
                if self.over() {
                    return Ok(None);
                }
                Ok::<_, String>(match self.replay(less, &key)? {
                    Replay::Shown(q) => {
                        *p = q;
                        Some(p.steps.clone())
                    }
                    _ => None,
                })
            })
            .map(|_| ());
            let b = &mut self.book.bugs[i];
            (b.steps, b.trace) = (p.steps.clone(), p.trace.clone());
            self.write_bug(i, &p.tree);
            self.save();
        }
        self.app = None;
        self.at = None;
        // Proven is proven, also when the hunt has to end in the middle of the shortening.
        cut
    }

    fn keep(&mut self, f: Found, steps: Vec<Step>, tree: String, trace: String, state: State) {
        let i = match self.book.known(&f) {
            Some(i) => i,
            None => {
                let mut bug = Bug::new(self.book.bugs.len() + 1, f.rule, f.about.clone());
                bug.build = self.book.build;
                self.book.bugs.push(bug);
                self.book.bugs.len() - 1
            }
        };
        let b = &mut self.book.bugs[i];
        (b.title, b.expected, b.seen, b.steps, b.trace, b.state) = (f.title, f.expected, f.seen, steps, trace, state);
        if state == State::Proven
            && f.rule.needs_a_look()
            && let Some(judge) = &mut self.judge
        {
            let report = format!("{}\nThe window:\n{}", b.report(), short_tree(&tree));
            if let Some((bug, why)) = judge.is_a_bug(&report) {
                b.note = format!("Claude: {why}");
                if !bug {
                    b.state = State::Meant;
                }
            }
            let line = format!("  {}: {}", b.state.name(), b.note);
            self.say(&line);
        }
        self.write_bug(i, &tree);
        self.save();
    }

    fn bug_folder(&self, i: usize) -> PathBuf {
        self.dir.join("bugs").join(self.book.bugs[i].n.to_string())
    }

    fn write_bug(&self, i: usize, tree: &str) {
        let at = self.bug_folder(i);
        let _ = std::fs::create_dir_all(&at);
        let _ = std::fs::write(at.join("report.md"), self.book.bugs[i].report());
        if !tree.is_empty() {
            let _ = std::fs::write(at.join("window.txt"), tree);
        }
        let shot = self.dir.join("shot.png");
        if shot.exists() {
            let _ = std::fs::rename(&shot, at.join("window.png"));
        }
    }

    /// Does steps from a fresh start and says whether the find `key` shows.
    fn replay(&mut self, steps: &[Step], key: &str) -> Result<Replay, String> {
        self.book.counts.replays += 1;
        let _ = std::fs::remove_file(self.dir.join("shot.png"));
        match self.start(false)? {
            After::Seen(_) => {}
            After::Crashed(c) => return Ok(Replay::CantDo(format!("it crashes at the start: {}", short(&c.trace, 400)))),
            _ => return Ok(Replay::CantDo("its window does not open".into())),
        }
        let mut found = check::standing(&self.now, &[]);
        found.extend(check::standing_live(&self.now));
        let mut trace = String::new();
        let shown = |found: Vec<Found>, n: usize, seen: &Seen, trace: &str| {
            found.into_iter().find(|f| f.key() == key).map(|found| Box::new(Proof { steps: steps[..n].to_vec(), found, tree: seen.tree(), trace: trace.to_string() }))
        };
        if let Some(p) = shown(found, 0, &self.now, "") {
            self.shoot();
            return Ok(Replay::Shown(p));
        }
        for (n, step) in steps.iter().enumerate() {
            let before = self.now.clone();
            let acted = self.act(step)?;
            if let After::Crashed(c) = &acted.after {
                trace = c.trace.clone();
            }
            let alive = matches!(acted.after, After::Seen(_));
            if let Some(p) = shown(acted.found, n + 1, if alive { &self.now } else { &before }, &trace) {
                self.shoot();
                return Ok(Replay::Shown(p));
            }
            match acted.after {
                After::Seen(_) => {}
                After::Missing(why) => return Ok(Replay::CantDo(format!("step {} ({}): {why}", n + 2, step.words()))),
                After::Crashed(c) => return Ok(Replay::CantDo(format!("step {} ({}): it crashed: {}", n + 2, step.words(), short(&c.trace, 400)))),
                After::Hung(s) => return Ok(Replay::CantDo(format!("step {} ({}): it hung for {s} seconds", n + 2, step.words()))),
                After::Ended if n + 1 < steps.len() => return Ok(Replay::CantDo(format!("step {} ({}): the program ended", n + 2, step.words()))),
                After::Ended => {}
            }
        }
        Ok(Replay::Gone)
    }

    /// A picture of the window in front, for the report. None of a file window (it lists the
    /// user's files), and none when the program has no picture on a hidden desktop.
    fn shoot(&self) {
        if self.now.files {
            return;
        }
        let Some(w) = &self.now.front else { return };
        let Ok((img, _)) = grab_window_print(windows::Win32::Foundation::HWND(w.hwnd as *mut _)) else { return };
        if !see::is_blank(&img)
            && let Ok(png) = WicEncoder::new().and_then(|e| e.encode_png(&img))
        {
            let _ = std::fs::write(self.dir.join("shot.png"), png);
        }
    }

    // ---- repairs ----

    fn may_send(&self) -> bool {
        self.opt.fix && self.tree.is_some() && self.book.counts.prompts - self.prompts_before < self.opt.prompts
    }

    /// Looks after the agent: takes what it made, sends it the next bug.
    fn tend(&mut self) -> Result<(), String> {
        if let Some((i, answer)) = self.answered.take() {
            self.receive(i, Ok(answer))?;
        }
        if let Some(answer) = self.work.as_ref().and_then(Work::done)
            && let Some(work) = self.work.take()
        {
            self.receive(work.bug, answer)?;
        }
        if self.work.is_none() && self.may_send() && !self.asked_to_pause() {
            self.send()?;
        }
        Ok(())
    }

    fn send(&mut self) -> Result<(), String> {
        let (i, last) = match self.again.take() {
            Some((i, why)) => (i, Some(why)),
            None => match self.book.next_bug() {
                Some(i) => (i, None),
                None => return Ok(()),
            },
        };
        // Another fix may have taken this one along, or changed what its steps go by.
        if last.is_none() && self.book.bugs[i].build != self.book.build {
            let b = self.book.bugs[i].clone();
            let now = self.replay(&b.steps, &b.key())?;
            self.app = None;
            self.at = None;
            match now {
                Replay::Shown(_) => self.book.bugs[i].build = self.book.build,
                Replay::Gone => {
                    self.set(i, State::Fixed, "Gone with another fix.");
                    self.save();
                    return Ok(());
                }
                Replay::CantDo(why) => {
                    self.set(i, State::Once, &format!("Its steps can't be done on the new build: {why}"));
                    self.save();
                    return Ok(());
                }
            }
        }
        let Some(tree) = self.tree.clone() else { return Ok(()) };
        let window = std::fs::read_to_string(self.bug_folder(i).join("window.txt")).unwrap_or_default();
        let b = &mut self.book.bugs[i];
        let prompt = fix::prompt(&self.spec.name, &self.spec.about, b, &window, last.as_deref());
        b.sent += 1;
        b.state = State::Sent;
        let (n, sent, title) = (b.n, b.sent, b.title.clone());
        self.book.counts.prompts += 1;
        let _ = std::fs::write(self.bug_folder(i).join(format!("prompt-{sent}.md")), &prompt);
        self.say(&format!("Sent to an agent (try {sent}): {n}. {title}"));
        self.work = Some(Work::start(i, &tree.folder, &self.opt.agent, prompt)?);
        self.save();
        Ok(())
    }

    fn set(&mut self, i: usize, state: State, note: &str) {
        let b = &mut self.book.bugs[i];
        b.state = state;
        b.note = if b.note.is_empty() { note.to_string() } else { format!("{}\n{note}", b.note) };
        let line = format!("{}. {}: {}", b.n, state.name(), short(note, 200));
        self.say(&line);
        self.write_bug(i, "");
    }

    /// Builds what an agent made and does the bug's steps again.
    fn receive(&mut self, i: usize, answer: Result<String, String>) -> Result<(), String> {
        let Some(tree) = self.tree.clone() else { return Ok(()) };
        let sent = self.book.bugs[i].sent;
        let said = answer.clone().unwrap_or_else(|e| e);
        let _ = std::fs::write(self.bug_folder(i).join(format!("answer-{sent}.md")), &said);
        let (said, leads) = fix::answer_and_leads(&said);
        for l in leads.into_iter().filter(|l| !self.book.leads.contains(l)).collect::<Vec<_>>() {
            self.say(&format!("The agent also saw: {l}"));
            self.book.leads.push(l);
        }
        let changed = tree.changed()?;
        let _ = std::fs::write(self.bug_folder(i).join(format!("change-{sent}.diff")), tree.diff());
        if said.trim_start().to_uppercase().starts_with("NOT A BUG") {
            // What an earlier try of it changed goes too.
            if !changed.is_empty() {
                tree.undo()?;
            }
            self.set(i, State::Disputed, &format!("The agent: {said}"));
            self.save();
            return Ok(());
        }
        let verdict = match answer {
            Err(e) => Err(e),
            Ok(_) if changed.is_empty() => Err(format!("No file was changed. The agent said: {}", short(&said, 300))),
            Ok(_) => self.try_build(i, &tree)?,
        };
        self.app = None;
        self.at = None;
        match verdict {
            Ok(exe) => {
                let b = &self.book.bugs[i];
                let message = format!("{}\n\nFound, and checked after the fix, by a Clippy Clappy hunt.\n\n{}", fix_title(&b.title), short(&said, 600));
                let commit = tree.commit(&message)?;
                self.book.build += 1;
                std::fs::write(self.build_folder(self.book.build).with_extension("commit"), tree.head()?).map_err(|e| e.to_string())?;
                self.exe = exe;
                self.book.bugs[i].commit = commit;
                self.set(i, State::Fixed, &format!("Build {}: the steps were done again twice and it is gone. The agent: {}", self.book.build, short(&said, 500)));
            }
            Err(why) => {
                if sent >= TRIES {
                    tree.undo()?;
                    self.set(i, State::GivenUp, &format!("After {sent} tries: {why}"));
                } else {
                    self.set(i, State::Proven, &format!("Try {sent} did not hold: {why}"));
                    self.again = Some((i, why));
                }
            }
        }
        self.save();
        Ok(())
    }

    /// The build an agent's changes make, once the bug is gone from it and what worked still
    /// does. The other `Err`: why it is not good enough, for the agent.
    fn try_build(&mut self, i: usize, tree: &Tree) -> Result<Result<PathBuf, String>, String> {
        self.hold()?;
        self.app = None;
        let to = self.build_folder(self.book.build + 1);
        let _ = std::fs::remove_dir_all(&to);
        let exe = match tree.build(&self.spec.build, &self.spec.run, &to) {
            Ok(exe) => exe,
            Err(e) => return Ok(Err(format!("It does not build:\n{e}"))),
        };
        let tests = tree.tests_changed();
        if !tests.is_empty() {
            return Ok(Err(format!(
                "It changes what the program's own tests expect ({}). Put them back as they were. If they say that it is meant to be so, change nothing and answer NOT A BUG; else fix it so that they still hold.",
                tests.join(", ")
            )));
        }
        let old = std::mem::replace(&mut self.exe, exe.clone());
        let bug = self.book.bugs[i].clone();
        let mut bad = None;
        for _ in 0..2 {
            match self.replay(&bug.steps, &bug.key())? {
                Replay::Gone => {}
                Replay::Shown(p) if self.put_right(&bug, &p.tree) => {}
                Replay::Shown(p) => bad = Some(format!("The steps still show it. {}\nThe window then:\n{}", p.found.seen, short_tree(&p.tree))),
                Replay::CantDo(why) => bad = Some(format!("The steps can't be done any more, so it can't be told whether it is fixed: {why}")),
            }
            if bad.is_some() {
                break;
            }
        }
        if bad.is_none() {
            bad = self.still_works(i)?;
        }
        self.exe = old;
        Ok(match bad {
            Some(why) => Err(why),
            None => Ok(exe),
        })
    }

    /// Words that misled may stay as a part of better ones: Claude reads the window again.
    fn put_right(&mut self, bug: &Bug, tree: &str) -> bool {
        let words = matches!(bug.steps.last(), Some(Step::Expect(Expect::NoText(_))));
        let Some(judge) = self.judge.as_mut().filter(|_| words) else { return false };
        judge.is_put_right(&bug.report(), tree).is_some_and(|(right, _)| right)
    }

    /// The bugs fixed before stay fixed, and the screens there were can still be reached.
    fn still_works(&mut self, but: usize) -> Result<Option<String>, String> {
        let fixed: Vec<Bug> = self.book.bugs.iter().enumerate().filter(|(i, b)| *i != but && b.state == State::Fixed && !b.commit.is_empty()).map(|(_, b)| b.clone()).collect();
        for b in fixed.iter().rev().take(5) {
            if let Replay::Shown(p) = self.replay(&b.steps, &b.key())?
                && !self.put_right(b, &p.tree)
            {
                return Ok(Some(format!("It brings back a bug that was fixed: {} ({})", b.title, b.seen)));
            }
        }
        let mut screens: Vec<(String, String, Vec<Step>)> =
            self.book.screens.iter().filter(|s| s.lost == 0 && !s.route.is_empty() && !s.route.iter().any(|s| matches!(s, Step::Restart))).map(|s| (s.title.clone(), s.window.clone(), s.first.clone().unwrap_or_else(|| s.route.clone()))).collect();
        screens.sort_by_key(|s| s.2.len());
        for (title, window, route) in screens.into_iter().take(6) {
            if let Replay::CantDo(why) = self.replay(&route, "")? {
                // A route that never held says nothing about the fix.
                if why.contains("crashed") || why.contains("hung") {
                    return Ok(Some(format!("On the way to the window \"{title}\": {why}")));
                }
            } else if self.now.window_key() != window {
                return Ok(Some(format!("The window \"{title}\" can't be reached as before: {}", route.iter().map(Step::words).collect::<Vec<_>>().join(" "))));
            }
        }
        Ok(None)
    }

    // ---- the loop ----

    fn go(&mut self) -> Result<(), String> {
        let mut failed_starts = 0;
        while !self.over() {
            self.tend()?;
            self.hear_doubts(false)?;
            if self.over() {
                break;
            }
            if self.app.is_none() {
                if !self.begin()? {
                    failed_starts += 1;
                    if failed_starts > 2 && self.work.is_none() && self.again.is_none() {
                        return Err("it crashes at every start".into());
                    }
                    std::thread::sleep(Duration::from_secs(2));
                    continue;
                }
                failed_starts = 0;
                // Weighing what stands on the first window ends the program.
                if self.app.is_none() {
                    continue;
                }
            }
            if let Some(t) = self.next_try()? {
                self.attempt(&t)?;
                self.save();
                continue;
            }
            if self.app.is_none() || self.book.next_screen().is_some() {
                continue;
            }
            if self.book.settled < self.book.screens.len() {
                if let Err(e) = self.try_settings() {
                    self.book.settled = self.book.settled.saturating_sub(1);
                    return Err(e);
                }
                self.app = None;
                continue;
            }
            if self.judge.is_some() && (self.book.rounds < 2 || self.book.leads_checked < self.book.leads.len()) {
                self.book.rounds += 1;
                self.book.leads_checked = self.book.leads.len();
                if let Err(e) = self.run_checks() {
                    self.book.rounds -= 1;
                    return Err(e);
                }
                self.app = None;
                continue;
            }
            if !self.asked.is_empty() {
                self.hear_doubts(true)?;
                self.app = None;
                continue;
            }
            let waiting = self.work.is_some() || self.again.is_some() || (self.may_send() && self.book.next_bug().is_some());
            if self.book.pass_build != self.book.build && !waiting {
                if self.book.counts.passes + 1 >= self.opt.passes {
                    break;
                }
                self.say("Everything again, on the new build.");
                self.book.new_pass();
                self.app = None;
                continue;
            }
            if !waiting {
                self.say("Nothing left to try.");
                break;
            }
            // On a shared PC nobody waits for others with nothing left to do.
            if self.opt.yield_after.is_some() {
                break;
            }
            self.wander()?;
        }
        if self.opt.yield_after.is_some() {
            return self.leave_answer();
        }
        // An agent that is nearly done is waited for: its work is lost otherwise.
        while let Some(w) = &self.work
            && !self.told_to_stop()
        {
            if w.since.elapsed() > Duration::from_secs(1_260) {
                break;
            }
            match w.done() {
                Some(answer) => {
                    let bug = w.bug;
                    self.work = None;
                    self.receive(bug, answer)?;
                }
                None => std::thread::sleep(Duration::from_millis(500)),
            }
        }
        Ok(())
    }

    /// Waits for the agent with nothing of the test running, and keeps its answer for the next hunt.
    fn leave_answer(&mut self) -> Result<(), String> {
        self.app = None;
        let Some(w) = self.work.take() else { return Ok(()) };
        self.save();
        self.say("The rest waits for the agent; the next hunt builds and tries what it made.");
        let resting = self.dir.join(RESTING);
        std::fs::write(&resting, std::process::id().to_string()).map_err(|e| e.to_string())?;
        let mut free = Instant::now();
        while !self.told_to_stop() && w.since.elapsed() < Duration::from_secs(1_260) {
            if !self.asked_to_pause() {
                free = Instant::now();
            } else if self.opt.yield_after.is_some_and(|most| free.elapsed() > most) {
                // It goes with this process. A try that was cut off is none.
                let b = &mut self.book.bugs[w.bug];
                (b.sent, b.state) = (b.sent.saturating_sub(1), State::Proven);
                self.say("The agent was ended to make room as well; the next hunt sends the bug again.");
                break;
            }
            if let Some(answer) = w.done() {
                if let Ok(said) = answer {
                    let sent = self.book.bugs[w.bug].sent;
                    let _ = std::fs::write(self.bug_folder(w.bug).join(format!("answer-{sent}.md")), said);
                }
                break;
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        Ok(())
    }

    /// The next thing to try here; or a step on the way to a screen with something left.
    /// The hunt sets out for a screen, unless it did so too often for nothing.
    fn gives_up(&mut self, goal: usize, weight: u32) -> bool {
        let left = self.book.set_out(goal, weight);
        if left > 0 {
            self.say(&format!("Screen {}: {left} things there can't be got at any more.", goal + 1));
        }
        left > 0
    }

    fn next_try(&mut self) -> Result<Option<Try>, String> {
        let Some(at) = self.at else {
            self.app = None;
            return Ok(None);
        };
        if let Some(t) = self.choices(at).into_iter().find(|t| !self.book.done(at, &t.id)) {
            return Ok(Some(t));
        }
        // What was listed once and is not to be had now (greyed out since) is not waited for.
        self.book.stand_idle(at);
        if let Some((way, goal)) = self.book.way_to_work(at) {
            if self.gives_up(goal, 1) {
                return Ok(None);
            }
            for step in &way {
                if !matches!(self.act(step)?.after, After::Seen(_)) {
                    break;
                }
            }
            if self.app.is_some() {
                self.arrive();
            }
            // It may lead elsewhere than it did, or nowhere.
            self.book.led_to(at, &way, self.at);
            return Ok(None);
        }
        let Some(goal) = self.book.next_screen() else { return Ok(None) };
        let route = self.book.screens[goal].route.clone();
        if route.is_empty() && goal == at {
            return Ok(None);
        }
        if self.gives_up(goal, 3) || !self.begin()? || self.app.is_none() {
            return Ok(None);
        }
        for step in &route {
            if !matches!(self.act(step)?.after, After::Seen(_)) {
                break;
            }
        }
        if self.app.is_some() {
            self.arrive();
        }
        if self.at == Some(goal) {
            self.book.screens[goal].first = None;
        } else {
            self.book.lose(goal);
        }
        Ok(None)
    }

    fn dice(&mut self, of: usize) -> usize {
        self.dice ^= self.dice << 13;
        self.dice ^= self.dice >> 7;
        self.dice ^= self.dice << 17;
        (self.dice % of.max(1) as u64) as usize
    }

    /// While an agent works and everything was tried once: things in an order nobody planned.
    fn wander(&mut self) -> Result<(), String> {
        let Some(at) = self.at else {
            self.app = None;
            return Ok(());
        };
        let all = self.choices(at);
        if all.is_empty() || self.trail.len() > 25 {
            self.app = None;
            return Ok(());
        }
        let n = self.dice(all.len());
        let t = Try { id: format!("random|{}", all[n].id), steps: all[n].steps.clone() };
        self.attempt(&t)?;
        self.save();
        Ok(())
    }

    /// Changes the settings of each screen, closes the program, and looks which are kept.
    fn try_settings(&mut self) -> Result<(), String> {
        while self.book.settled < self.book.screens.len() {
            let i = self.book.settled;
            if self.over() {
                return Ok(());
            }
            let there = self.go_to(i)?;
            self.book.settled += 1;
            if !there {
                continue;
            }
            let (route, window) = (self.book.screens[i].route.clone(), self.book.screens[i].window.clone());
            let held = |t: &Thing| self.book.screens[i].held.contains_key(&t.key()) || !self.book.screens[i].vetted.contains(&t.key());
            let mut steps = route.clone();
            let mut set: Vec<(Target, String, String)> = Vec::new();
            for (n, t) in self.now.things.iter().enumerate().filter(|(_, t)| t.enabled && t.visible && !held(t)).take(60) {
                let (to, old) = (self.now.target(n), check::held(t));
                if t.kind == Kind::Check {
                    set.push((to.clone(), old.clone(), if old == "on" { "off" } else { "on" }.into()));
                    steps.push(Step::Press(to));
                } else if t.kind == Kind::Text && old.chars().count() < 60 {
                    let new = old.trim().parse::<i64>().map_or_else(|_| "kept".to_string(), |v| (v + 1).to_string());
                    set.push((to.clone(), old, new.clone()));
                    steps.push(Step::Type(to, new));
                }
            }
            if set.len() < 2 {
                continue;
            }
            let ok = self.now.things.iter().enumerate().find(|(_, t)| t.kind == Kind::Button && t.enabled && !held(t) && ["ok", "save", "apply", "done"].contains(&t.name.to_lowercase().as_str()));
            steps.extend(ok.map(|(n, _)| Step::Press(self.now.target(n))));
            steps.push(Step::Restart);
            steps.extend(route.iter().cloned());
            let mut fine = true;
            for step in &steps[route.len()..] {
                if !matches!(self.act(step)?.after, After::Seen(_)) {
                    fine = false;
                    break;
                }
            }
            if !fine || self.now.window_key() != window {
                continue;
            }
            for (t, new, told) in check::forgotten(&window, &set, &self.now) {
                let e = Expect::Kept(t, new);
                let Some(mut f) = check::unmet(&e, &self.now) else { continue };
                (f.title, f.expected, f.seen) = (told.title, told.expected, told.seen);
                if self.book.known(&f).is_none() {
                    let way: Vec<Step> = steps.iter().cloned().chain([Step::Expect(e)]).collect();
                    self.weigh_by(f, vec![way])?;
                }
            }
        }
        Ok(())
    }

    /// A fresh start and the way to a screen.
    fn go_to(&mut self, screen: usize) -> Result<bool, String> {
        loop {
            let (route, window) = (self.book.screens[screen].route.clone(), self.book.screens[screen].window.clone());
            let mut there = matches!(self.start(false)?, After::Seen(_));
            for step in &route {
                there = there && matches!(self.act(step)?.after, After::Seen(_));
            }
            if there && self.now.window_key() == window {
                return Ok(true);
            }
            // The guess was wrong: once more by the way it was first reached.
            match &self.book.screens[screen].first {
                Some(first) if *first != route => self.book.lose(screen),
                _ => return Ok(false),
            }
        }
    }

    /// Has Claude write checks from what the program says of itself, and does them.
    fn run_checks(&mut self) -> Result<(), String> {
        let mut known: Vec<Target> = Vec::new();
        let mut screens = String::new();
        for i in 0..self.book.screens.len() {
            if self.over() {
                return Ok(());
            }
            if self.book.screens[i].route.len() > 4 || screens.len() > 24_000 || !self.go_to(i)? || self.now.files {
                continue;
            }
            let route = self.book.screens[i].route.clone();
            let s = &self.book.screens[i];
            for (n, t) in self.now.things.iter().enumerate() {
                if s.vetted.contains(&t.key()) && !s.held.contains_key(&t.key()) {
                    known.push(self.now.target(n));
                }
            }
            let alone: Vec<&str> = s.held.iter().filter(|(_, why)| *why != book::FRAME).filter_map(|(k, _)| k.split('|').rfind(|p| !p.is_empty())).collect();
            let how = if route.is_empty() { "opens at the start".to_string() } else { route.iter().map(Step::words).collect::<Vec<_>>().join(" ") };
            screens.push_str(&format!("<window how=\"{}\">\n{}</window>\nNot to be used here: {}\n\n", how.replace('"', "'"), self.now.tree(), alone.join(", ")));
        }
        let readme = self.tree.as_ref().and_then(|t| std::fs::read_to_string(t.folder.join("README.md")).ok()).map(|t| t.chars().take(6_000).collect::<String>()).unwrap_or_default();
        let done = self.book.checked.clone();
        let leads = self.book.leads.clone();
        let Some(judge) = &mut self.judge else { return Ok(()) };
        let checks = judge.checks(&screens, &known, &done, &readme, &leads);
        self.say(&format!("{} checks from what it says of itself.", checks.len()));
        for (why, steps) in checks {
            if self.over() {
                return Ok(());
            }
            self.tend()?;
            let words = steps.iter().map(Step::words).collect::<Vec<_>>().join(" ");
            let started = self.start(false)?;
            self.book.counts.checks += 1;
            self.book.checked.push(words);
            if !matches!(started, After::Seen(_)) {
                continue;
            }
            let mut found = Vec::new();
            for step in &steps {
                let acted = self.act(step)?;
                found.extend(acted.found);
                if !matches!(acted.after, After::Seen(_)) {
                    break;
                }
            }
            for mut f in found {
                if self.book.known(&f).is_none() {
                    if f.rule == Rule::Unmet {
                        f.seen = format!("{} The promise: {why}", f.seen);
                    }
                    self.weigh_by(f, vec![steps.clone()])?;
                }
            }
        }
        Ok(())
    }

    fn save(&mut self) {
        self.book.counts.seconds = self.kept_seconds + self.began.elapsed().saturating_sub(self.paused).as_secs();
        self.book.save(&self.dir);
        let _ = std::fs::write(self.dir.join("report.md"), self.book.summary(&self.spec.name, self.tree.as_ref().map(|t| t.branch.as_str())));
    }

    fn finish(&mut self) {
        self.app = None;
        // Begun and not judged: the next hunt does it again.
        let open: Vec<(usize, String)> = self.trying.take().into_iter().chain(self.asked.drain(..).filter_map(|a| a.of)).collect();
        for (i, id) in open {
            self.book.screens[i].tried.remove(&id);
        }
        self.save();
        let _ = std::fs::remove_dir_all(self.data());
        let _ = std::fs::remove_file(self.dir.join("STOP"));
        let _ = std::fs::remove_file(self.dir.join(RESTING));
        let text = self.book.summary(&self.spec.name, self.tree.as_ref().map(|t| t.branch.as_str()));
        let mut asked = HashMap::new();
        if let Some(j) = &self.judge {
            asked.insert("asked", j.asked);
            asked.insert("failed", j.failed);
        }
        self.say(&text);
        if !asked.is_empty() {
            self.say(&format!("Claude was asked {} times, {} without a usable answer.", asked["asked"], asked["failed"]));
        }
    }
}

fn copy(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for e in std::fs::read_dir(from)?.flatten() {
        let at = to.join(e.file_name());
        if e.file_type()?.is_dir() { copy(&e.path(), &at)? } else { std::fs::copy(e.path(), at).map(|_| ())? }
    }
    Ok(())
}

fn short_tree(tree: &str) -> String {
    tree.chars().take(5_000).collect()
}

/// "Fix: ..." from what the bug is called.
fn fix_title(title: &str) -> String {
    format!("Fix: {}", short(title, 90))
}

fn end_process(pid: u32) {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Threading::{OpenProcess, PROCESS_TERMINATE, TerminateProcess};
    unsafe {
        if let Ok(h) = OpenProcess(PROCESS_TERMINATE, false, pid) {
            let _ = TerminateProcess(h, 1);
            let _ = CloseHandle(h);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_second_window_is_waited_for_as_long_as_the_first_took_and_no_minute() {
        let ms = Duration::from_millis;
        assert!(second_window(ms(1_500)) > ms(1_500 + 800), "asked for one after the other");
        assert!(second_window(ms(100)) < ms(1_000));
        assert_eq!(second_window(ms(60_000)), ms(10_000));
    }

    #[test]
    fn a_spec_says_what_is_wrong_with_it() {
        let at = Path::new(r"C:\specs");
        let ok = Spec::from_json(&json!({"name": "My App", "repo": "..\\repo", "folder": "app", "run": "bin\\app.exe", "build": ["cargo", "build"], "avoid": ["undo"]}), at).unwrap();
        assert_eq!((ok.slug().as_str(), ok.build.len()), ("my-app", 2));
        for (bad, why) in [
            (json!({"name": "x"}), "run"),
            (json!({"run": "x.exe"}), "name"),
            (json!({"name": "../up", "run": "x"}), "name"),
            (json!({"name": "x", "run": "x", "bild": []}), "bild"),
            (json!({"name": "x", "run": "x", "build": "cargo build"}), "build"),
        ] {
            assert!(Spec::from_json(&bad, at).unwrap_err().contains(why), "{bad}");
        }
    }

    #[test]
    fn the_users_word_goes_by_whole_names_and_the_users_no_by_any_part() {
        let t = |name: &str| see::tests::thing(Kind::Button, name, (0, 0));
        let list = ["Limit".to_string()];
        assert!(Spec::says(&list, &t("Undo limits"), false) && !Spec::says(&list, &t("Undo limits"), true));
        assert!(Spec::says(&list, &t("limit"), true));
        assert!(!Spec::says(&["".to_string()], &t("Go"), false));
    }

    #[test]
    fn a_file_that_grew_is_a_file_that_changed() {
        let dir = std::env::temp_dir().join(format!("clappy-hunt-files-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("in")).unwrap();
        let list = || {
            let mut m = BTreeMap::new();
            files_in(&dir, &mut m);
            m
        };
        let a = list();
        std::fs::write(dir.join("in/x.txt"), "1").unwrap();
        let b = list();
        std::fs::write(dir.join("in/x.txt"), "12").unwrap();
        let c = list();
        std::fs::write(dir.join("written.txt"), "its own log").unwrap();
        let d = list();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(a != b && b != c && c == d);
    }
}

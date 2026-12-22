//! Tasks of several steps, worked out over the window's real controls instead of its picture.
//!
//! The model gets the controls as a list of names and states and answers with the next steps in
//! words (`press "File"`, `type in "City": Oslo`). Each step finds its control by name at the
//! moment it runs, so one answer can go through a menu that was not open yet, and is carried out
//! through UI Automation: exact, a few milliseconds each, and without the pointer.
//!
//! The loop ([`run`]) sees a [`Desk`] and a [`Brain`], so its rules are tested without either.

use crate::controls::{self, Control, Kind, Read, Snapshot, normalize_name};
use crate::ground;
use crate::providers::VisionModelSession;
use crate::takeover::TakeoverHandle;
use std::time::{Duration, Instant};

/// Said on stderr only when asked (`CLIPPY_CLAPPY_DEBUG`): it names what is in the user's window.
macro_rules! note {
    ($($arg:tt)*) => {
        if debug() {
            eprintln!($($arg)*);
        }
    };
}

fn debug() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("CLIPPY_CLAPPY_DEBUG").is_some())
}

/// The instructions and the worked examples: read by the benchmark (`tests/bench`) too.
const PROMPT: &str = include_str!("planner.txt");

/// What an answer may look like. Any name is allowed: held to the names in the list, a model
/// that wants "Undo" before its menu is open presses whatever else is there.
pub const GRAMMAR: &str = r#"root ::= "need: " [^\n]+ "\n" ("done" | "cant" | step ("\n" step)* ("\ndone")?)
step ::= ("press " | "open " | "enter in " | "clear " | "go to " | "turn on " | "turn off ") nm | "set " nm " to " [^\n]+ | "type in " nm ": " [^\n]+
nm ::= "\"" [^"\n]+ "\"" "#;

/// A window longer than this shows the controls that fit the task best.
const MAX_ROWS: usize = 90;
const MAX_TURNS: usize = 14;
/// This many of a drop-down's choices are shown.
const MAX_CHOICES: usize = 12;
/// This many short texts of the window are shown.
const MAX_TEXTS: usize = 14;
/// Higher than this, in pixels, a text box is for more than one line.
const TALL: i32 = 70;

/// Whether a sentence no rule knows is something to do or just talk: `do` or `talk`.
const DO_OR_TALK: &[(&str, &str)] = &[
    ("system", "Someone speaks to their PC's assistant. Say do when they want something done in an app or on the PC: written, sent, \
        changed, picked, added, sorted, looked up in the app. Say talk when they chat, ask about the world, or say something that asks for nothing."),
    ("user", "dark mode please"),
    ("assistant", "do"),
    ("user", "what a week it was"),
    ("assistant", "talk"),
    ("user", "I'd rather have the blue one, and two of them"),
    ("assistant", "do"),
    ("user", "why is the sea salty"),
    ("assistant", "talk"),
    ("user", "let Priya know I got the keys"),
    ("assistant", "do"),
    ("user", "so she never came back"),
    ("assistant", "talk"),
];

pub fn wants_doing(text: &str, session: &dyn VisionModelSession) -> bool {
    let mut messages = DO_OR_TALK.to_vec();
    messages.push(("user", text));
    let said = session.plan(&messages, r#"root ::= "do" | "talk""#);
    matches!(said, Some(Ok(a)) if a.trim() == "do")
}

/// (role, text) messages that come before every question.
pub fn preamble() -> Vec<(&'static str, &'static str)> {
    let mut parts = PROMPT.split("\n### ");
    let mut out = vec![("system", parts.next().unwrap_or("").trim())];
    out.extend(parts.filter_map(|p| p.split_once('\n')).map(|(role, text)| (role.trim(), text.trim())));
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Do {
    Press,
    Open,
    Turn(bool),
    Set(String),
    Type(String),
    Clear,
    Enter,
    GoTo,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub what: Do,
    pub name: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    More,
    Done,
    Cant,
}

/// An answer, read: what is missing, the steps, and whether that is the end of it.
pub fn parse(answer: &str) -> (String, Vec<Step>, Verdict) {
    let (mut need, mut steps, mut verdict) = (String::new(), Vec::new(), Verdict::More);
    for line in answer.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if let Some(n) = line.strip_prefix("need:") {
            need = n.trim().to_string();
            continue;
        }
        match line {
            "done" => {
                verdict = Verdict::Done;
                break;
            }
            "cant" => {
                verdict = Verdict::Cant;
                break;
            }
            _ => {}
        }
        let Some((verb, rest)) = line.split_once(" \"") else { continue };
        let Some((name, tail)) = rest.split_once('"') else { continue };
        let plain = |s: &str| s.trim().trim_matches('"').trim().to_string();
        let what = match verb {
            "press" => Do::Press,
            "open" => Do::Open,
            "turn on" => Do::Turn(true),
            "turn off" => Do::Turn(false),
            "enter in" => Do::Enter,
            "clear" => Do::Clear,
            "go to" => Do::GoTo,
            "set" => match tail.strip_prefix(" to ") {
                Some(v) if !plain(v).is_empty() => Do::Set(plain(v)),
                _ => continue,
            },
            "type in" => match tail.strip_prefix(": ") {
                Some(v) if !plain(v).is_empty() => Do::Type(plain(v)),
                Some(_) => Do::Clear,
                None => continue,
            },
            _ => continue,
        };
        let step = Step { what, name: name.trim().to_string() };
        // Small models fall into saying one line over and over.
        let again = steps.iter().rev().take_while(|s| **s == step).count();
        if again < 2 && steps.len() < 24 {
            steps.push(step);
        }
    }
    (need, steps, verdict)
}

/// A control as the model is shown it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub name: String,
    pub kind: Kind,
    /// A switch drawn as a button or a row.
    pub toggles: bool,
    pub on: Option<bool>,
    pub value: Option<String>,
    /// What a closed drop-down offers, when it says.
    pub choices: Vec<String>,
    /// A box for writing of any length, not one line.
    pub tall: bool,
    /// Its place in the desk's own list.
    pub at: usize,
}

impl Row {
    fn is_switch(&self) -> bool {
        self.kind == Kind::Check || self.toggles
    }

    /// Pressing it goes somewhere, and undoes nothing.
    fn leads_on(&self) -> bool {
        matches!(self.kind, Kind::Link | Kind::Tab | Kind::MenuItem | Kind::TreeItem)
    }

    fn line(&self) -> String {
        let kind = match self.kind {
            Kind::Text => "text",
            _ if self.toggles && self.kind != Kind::Check => "switch",
            k => k.label(),
        };
        let state = match (self.kind, self.on) {
            (Kind::Text | Kind::Combo, _) => {
                let held = clip(&self.value.clone().unwrap_or_default().replace(['\r', '\n'], " "), 60);
                let offers = self.choices.iter().take(MAX_CHOICES).map(|c| clip(c, 24)).collect::<Vec<_>>().join(", ");
                match self.choices.len() {
                    0 => format!(" = \"{held}\""),
                    n if n > MAX_CHOICES => format!(" = \"{held}\" ({offers}, ...)"),
                    _ => format!(" = \"{held}\" ({offers})"),
                }
            }
            (Kind::Radio | Kind::Check, Some(on)) => format!(" ({})", if on { "on" } else { "off" }),
            (_, Some(on)) if self.toggles => format!(" ({})", if on { "on" } else { "off" }),
            (_, Some(true)) => " (selected)".into(),
            _ => String::new(),
        };
        format!("{kind} \"{}\"{state}", self.name)
    }
}

fn clip(s: &str, n: usize) -> String {
    let s = s.trim();
    if s.chars().count() <= n { s.to_string() } else { s.chars().take(n - 1).chain(['\u{2026}']).collect() }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct View {
    pub title: String,
    pub rows: Vec<Row>,
    /// The page's heading.
    pub page: String,
    /// Words on the page that are no control: a total, "Sent".
    pub texts: Vec<String>,
    /// Other windows that could be brought here.
    pub others: Vec<String>,
}

impl View {
    pub fn text(&self) -> String {
        let mut out = format!("Window: {}", self.title);
        if !self.page.is_empty() {
            out.push_str("\nPage: ");
            out.push_str(&self.page);
        }
        if !self.texts.is_empty() {
            out.push_str("\nIt says: ");
            out.push_str(&self.texts.join(" | "));
        }
        for r in &self.rows {
            out.push('\n');
            out.push_str(&r.line());
        }
        if !self.others.is_empty() {
            out.push_str("\nOther windows: ");
            out.push_str(&self.others.iter().map(|w| format!("\"{w}\"")).collect::<Vec<_>>().join(", "));
        }
        out
    }

    /// The row a step names: the name as shown, then the same words, then a name that starts
    /// with them, then the one name that has them all.
    pub fn find(&self, name: &str, fits: impl Fn(&Row) -> bool) -> Option<&Row> {
        let rows: Vec<&Row> = self.rows.iter().filter(|r| fits(r)).collect();
        which(name, rows.iter().map(|r| r.name.as_str())).map(|i| rows[i])
    }
}

/// The one of `names` that `name` means: the same, the same words, the only one that starts
/// with them, the only one that has them all.
fn which<'n>(name: &str, names: impl Iterator<Item = &'n str>) -> Option<usize> {
    let q = plain_words(name);
    if q.is_empty() {
        return None;
    }
    let names: Vec<&str> = names.collect();
    let words: Vec<Vec<String>> = names.iter().map(|n| plain_words(n)).collect();
    let only = |test: &dyn Fn(&Vec<String>) -> bool| {
        let mut hits = (0..words.len()).filter(|&i| test(&words[i]));
        hits.next().filter(|_| hits.next().is_none())
    };
    names
        .iter()
        .position(|n| *n == name)
        .or_else(|| words.iter().position(|n| *n == q))
        .or_else(|| only(&|n| n.starts_with(&q)))
        .or_else(|| only(&|n| q.iter().all(|w| n.contains(w))))
}

fn plain_words(s: &str) -> Vec<String> {
    normalize_name(s)
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

/// The question for one turn.
pub fn question(view: &View, task: &str, done: &[String]) -> String {
    let so_far = if done.is_empty() {
        "Nothing is done yet.".to_string()
    } else {
        format!("Already done, in order: {}\nWhat is left of the task, from here?", done.join("; "))
    };
    format!("{}\n\nTask: {task}\n{so_far}", view.text())
}

/// Presses that can't be taken back, and the words that ask for them. Pressed only when the
/// task has one of the words; the spending ones ask the user as well (`gate`).
const WEIGHTY: &[(&[&str], &[&str])] = &[
    (&["send", "send now", "post", "publish", "tweet", "share", "submit", "reply all"],
     &["send", "post", "publish", "tweet", "share", "submit", "email", "mail", "reply", "message", "text", "tell", "forward", "write", "answer", "ask"]),
    // Any label that begins so: "Clear finished", "Remove from cart", "Delete event".
    (&["delete *", "remove *", "erase *", "empty *", "clear *", "uninstall *", "discard *", "don't save", "format *", "move to trash"],
     &["delete", "remove", "erase", "empty", "uninstall", "discard", "clear", "trash", "bin", "cancel", "rid", "clean", "without", "format", "don't",
       "dont", "reset", "drop", "throw", "toss", "forget", "take", "over", "fresh", "blank", "wipe", "undo", "off"]),
    (&["reset", "factory reset", "restore defaults", "reset this pc"], &["reset", "restore", "default", "defaults"]),
    (&["sign out", "log out", "shut down", "restart", "restart now"],
     &["sign", "log", "shut", "restart", "reboot", "off", "out"]),
    (&["place order", "buy", "buy now", "pay", "pay now", "order now", "subscribe", "confirm order", "place your order"],
     &["order", "buy", "pay", "purchase", "check", "checkout", "subscribe", "newsletter", "sign"]),
];

/// `label` can't be taken back and nothing in the task asks for it.
pub fn not_asked_for(label: &str, task: &str) -> bool {
    let l = plain_words(label).join(" ");
    let fits = |x: &str| match x.strip_suffix(" *") {
        Some(first) => l.split(' ').next() == Some(first),
        None => plain_words(x).join(" ") == l,
    };
    // "my mail", "the message": the thing, not a wish to send one.
    const NOUNS: &[&str] = &["mail", "email", "message", "text", "post", "order", "share"];
    const OWNED: &[&str] = &["my", "the", "this", "that", "his", "her", "their", "last", "first", "new", "unread", "old"];
    let all = plain_words(task);
    let words: Vec<&String> = all
        .iter()
        .enumerate()
        .filter(|(i, w)| !(NOUNS.contains(&w.as_str()) && *i > 0 && OWNED.contains(&all[i - 1].as_str())))
        .map(|(_, w)| w)
        .collect();
    let has = |list: &[&str]| words.iter().any(|w| list.iter().any(|x| x.replace('\'', "") == **w || (x.len() > 3 && w.starts_with(x))));
    // "cancel the webcam order" speaks of an order and wants none placed.
    let undoing = words.iter().any(|w| ["cancel", "refund", "return", "undo"].contains(&w.as_str()));
    if undoing && ["order", "place", "buy", "pay", "confirm", "subscribe"].contains(&l.split(' ').next().unwrap_or("")) {
        return true;
    }
    WEIGHTY
        .iter()
        .any(|(labels, ask)| labels.iter().any(|x| fits(x)) && !has(ask))
}

/// Words for a box that the task never gave and the window doesn't show: an address, a long
/// number, a name out of thin air ("Kim"), a remark in place of the words ("(not given)").
/// A box for writing takes what the model writes, but no invented address or number.
pub fn made_up(text: &str, task: &str, view: &View, writing: bool) -> bool {
    if text.starts_with('(') && text.ends_with(')') && !task.contains(text) {
        return true;
    }
    let given = plain_words(&format!("{task} {}", view.text()));
    // "0" for "empty the amount", "4" out of nowhere: a number needs one in the task, in figures or words.
    const COUNTS: &[&str] = &[
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "twenty", "thirty", "fifty",
        "hundred", "half", "dozen", "couple", "pair", "both", "twice", "double", "zero", "another", "more", "less",
    ];
    if !text.trim().is_empty()
        && text.trim().chars().all(|c| c.is_ascii_digit() || ".,".contains(c))
        && !task.contains(|c: char| c.is_ascii_digit())
        && !plain_words(task).iter().any(|w| COUNTS.contains(&w.as_str()))
    {
        return true;
    }
    let words: Vec<String> = plain_words(text).into_iter().filter(|w| w.len() > 2 && w.chars().all(char::is_alphabetic)).collect();
    let stem = |w: &str| w.chars().take(4).collect::<String>();
    if !writing && !words.is_empty() && !words.iter().any(|w| given.iter().any(|g| stem(g) == stem(w))) {
        return true;
    }
    let squash = |s: &str| s.chars().filter(|c| c.is_alphanumeric() || *c == '@').collect::<String>().to_lowercase();
    let known = squash(task) + &squash(&view.text());
    text.split_whitespace().any(|w| {
        let digits = w.chars().filter(char::is_ascii_digit).count();
        let s = squash(w);
        ((w.contains('@') && w.contains('.')) || digits >= 5) && !known.contains(&s)
    })
}

/// What a small model writes into a box it was told to empty.
fn means_nothing(text: &str) -> bool {
    let bare = text.trim_matches(|c: char| "()[]<>\"' ".contains(c)).to_ascii_lowercase();
    ["", "0", "empty", "blank", "none", "nothing", "leave blank", "clear", "null", "n/a"].contains(&bare.as_str())
}

/// Why a step did not happen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Miss {
    /// The control would not do it: said to the model, which may find another way.
    NoEffect(String),
    /// Refused, declined or interrupted: the task ends.
    Stop(String),
}

/// The window the steps act on.
pub trait Desk {
    /// Its controls now. `None`: private, or a window that does not describe itself.
    fn look(&mut self, task: &str) -> Option<View>;
    /// Carry out `step` on the row at `at` of the last look. What was done, for the record.
    fn act(&mut self, step: &Step, row: &Row) -> Result<String, Miss>;
    /// Bring another window here.
    fn go_to(&mut self, name: &str) -> Result<String, Miss>;
    /// Something to say about the user: stopped, took over, or a word on how to go on.
    fn heard(&mut self) -> Result<Option<String>, String>;
    /// Called between two looks while waiting for the window to change.
    fn pause(&mut self) {
        std::thread::sleep(Duration::from_millis(25));
    }
}

/// The model: messages in (role, text), its answer out.
pub trait Brain {
    fn answer(&mut self, messages: &[(&str, &str)]) -> Result<String, String>;
    /// Whether [`Self::says_yes`] is worth asking.
    fn can_say(&self) -> bool {
        false
    }
    /// Yes or no to the last message. `None`: it can't say.
    fn says_yes(&mut self, _messages: &[(&str, &str)]) -> Option<bool> {
        None
    }
}

/// Is a task whose steps are listed finished? Asked before anything more is looked for: a page
/// often moves on by itself, and a step that is no longer there is not one that is missing.
const FINISHED: &[(&str, &str)] = &[
    ("system", "You are told a task and every step that was done for it. Say yes when those steps do all of the task, no when a part of it is still missing."),
    ("user", "Task: move the invoice to Archive\nDone: opened \"Invoice 12\"; set \"Folder\" to Archive"),
    ("assistant", "yes"),
    ("user", "Task: move the invoice to Archive\nDone: opened \"Invoice 12\""),
    ("assistant", "no"),
    ("user", "Task: put the pen and the ruler in my basket\nDone: opened \"Pen\"; pressed \"Add to basket\""),
    ("assistant", "no"),
    ("user", "Task: mute the sound\nDone: pressed \"Settings\"; turned off \"Sound\""),
    ("assistant", "yes"),
    ("user", "Task: cancel the hotel\nDone: pressed \"Trips\"; pressed \"Hotel Bristol\""),
    ("assistant", "no"),
    ("user", "Task: tell Kim I am late\nDone: pressed \"New message\"; typed \"Kim\" in \"To\"; typed \"I am late\" in \"Message\"; pressed \"Send\""),
    ("assistant", "yes"),
];

fn finished(brain: &mut dyn Brain, task: &str, done: &[String]) -> bool {
    let steps: Vec<&str> = done.iter().filter(|d| !d.starts_with('(')).map(String::as_str).collect();
    if steps.is_empty() {
        return false;
    }
    let q = format!("Task: {task}\nDone: {}", steps.join("; "));
    let mut messages = FINISHED.to_vec();
    messages.push(("user", &q));
    brain.says_yes(&messages) == Some(true)
}

/// The task speaks of more than one thing, or of doing it more than once.
fn asks_for_several(task: &str) -> bool {
    const SEVERAL: &[&str] = &[
        "and", "both", "all", "every", "each", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "times", "twice", "again",
        "many", "several", "everything", "them", "rest", "others", "until", "then", "also",
    ];
    plain_words(task).iter().any(|w| SEVERAL.contains(&w.as_str()) || w.chars().any(|c| c.is_ascii_digit())) || task.contains(',')
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum End {
    Done,
    /// This window can't do it; the words say what was missing.
    Cant(String),
    Stopped(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub done: Vec<String>,
    pub end: End,
    pub turns: usize,
}

/// Wait up to `ms` for a look that `ready` likes; the last look either way.
fn look_until(desk: &mut dyn Desk, task: &str, ms: u64, ready: &dyn Fn(&View) -> bool) -> Option<View> {
    let end = Instant::now() + Duration::from_millis(ms);
    loop {
        let view = desk.look(task);
        if view.as_ref().is_some_and(ready) || Instant::now() >= end {
            return view;
        }
        desk.pause();
    }
}

/// Said once to a model that gives up or goes in circles: where it has not looked.
fn look_further(view: &View, visited: &[String]) -> String {
    let left: Vec<&str> =
        view.rows.iter().filter(|r| r.leads_on() && !visited.contains(&r.name)).map(|r| r.name.as_str()).take(8).collect();
    format!("(it is not on this page. Not looked at yet: {}. Open the one that could lead to it; if none could, say cant)", left.join(", "))
}

fn is_search(name: &str) -> bool {
    plain_words(name).iter().any(|w| ["search", "find", "filter"].contains(&w.as_str()))
}

/// The list got shorter and nothing in it has the words that were searched for.
fn found_nothing(before: &View, now: &View, words: &str) -> bool {
    let q = plain_words(words);
    let rows = |v: &View| v.rows.iter().filter(|r| matches!(r.kind, Kind::Link | Kind::ListItem)).count();
    rows(now) < rows(before)
        && !now.rows.iter().any(|r| r.kind != Kind::Text && plain_words(&r.name).iter().any(|w| q.contains(w)))
}

/// One of the names in a menu bar, not an entry of an open menu: others stand beside it.
fn is_top_menu(row: &Row, view: &View) -> bool {
    const BAR: &[&str] = &["file", "edit", "view", "insert", "format", "tools", "window", "help", "image", "options", "settings"];
    row.kind == Kind::MenuItem
        && BAR.contains(&normalize_name(&row.name).as_str())
        && view.rows.iter().filter(|r| r.kind == Kind::MenuItem && BAR.contains(&normalize_name(&r.name).as_str())).count() > 1
}

/// The page that opened has a choice to make (a colour, a size) that the steps planned before it
/// was seen say nothing about.
fn unasked_choice(old: &View, new: &View, rest: &[Step]) -> bool {
    let choice = |r: &&Row| matches!(r.kind, Kind::Combo | Kind::Radio) && !old.rows.iter().any(|o| o.name == r.name);
    new.rows.iter().any(|r| choice(&r)) && !rest.iter().any(|s| aim(s, new).is_some_and(|(_, r)| choice(&r)))
}

/// The window shows things to fill in or press that it did not before.
fn fresh_controls(old: &View, new: &View) -> bool {
    new.rows.iter().any(|r| !matches!(r.kind, Kind::Link | Kind::ListItem) && !old.rows.iter().any(|o| o.name == r.name))
}

/// Which row a step is about, with the slips a small model makes forgiven.
fn aim<'v>(step: &Step, view: &'v View) -> Option<(Step, &'v Row)> {
    let any = |r: &Row| r.kind != Kind::Text;
    let same = |what: Do, r: &'v Row| Some((Step { what, name: r.name.clone() }, r));
    match &step.what {
        Do::Type(text) => {
            if let Some(r) = view.find(&step.name, |r| r.kind == Kind::Text) {
                return same(step.what.clone(), r);
            }
            // "type in" a drop-down picks from it
            view.find(&step.name, |r| r.kind == Kind::Combo).and_then(|r| same(Do::Set(text.clone()), r))
        }
        Do::Enter | Do::Clear => view.find(&step.name, |r| r.kind == Kind::Text).and_then(|r| same(step.what.clone(), r)),
        Do::Set(v) => {
            if let Some(r) = view.find(&step.name, |r| r.kind == Kind::Combo) {
                return same(step.what.clone(), r);
            }
            if let Some(r) = view.find(&step.name, |r| r.kind == Kind::Text) {
                return same(Do::Type(v.clone()), r);
            }
            if let Some(r) = view.find(&step.name, Row::is_switch)
                && let Some(on) = match v.to_lowercase().as_str() { "on" => Some(true), "off" => Some(false), _ => None }
            {
                return same(Do::Turn(on), r);
            }
            // "set Shipping to Express" where Express is a radio button of its own
            view.find(v, |r| matches!(r.kind, Kind::Radio | Kind::ListItem | Kind::Tab)).and_then(|r| same(Do::Press, r))
        }
        Do::Turn(on) => {
            if let Some(r) = view.find(&step.name, Row::is_switch) {
                return same(step.what.clone(), r);
            }
            if *on { view.find(&step.name, any).and_then(|r| same(Do::Press, r)) } else { None }
        }
        Do::Press | Do::Open | Do::GoTo => {
            let what = if step.what == Do::Open { Do::Open } else { Do::Press };
            let r = view.find(&step.name, any).or_else(|| view.find(&step.name, |_| true))?;
            match r.on {
                Some(on) if r.is_switch() => same(Do::Turn(!on), r),
                _ => same(what, r),
            }
        }
    }
}

/// Work `task` out on `desk`. `on_step` hears of each step as it is done.
pub fn run(task: &str, desk: &mut dyn Desk, brain: &mut dyn Brain, on_step: &mut dyn FnMut(&str)) -> Outcome {
    let mut task = task.to_string();
    let mut done: Vec<String> = Vec::new();
    let mut acted = 0usize;
    let mut asked: Vec<(String, Vec<Step>)> = Vec::new();
    let head = preamble();
    let mut turns = 0;
    // Told once to look behind a page or menu before giving up.
    let mut pushed_on = false;
    // The page last gone to, by what was pressed, and how it looked.
    let mut here: Option<(String, View)> = None;
    let mut visited: Vec<String> = Vec::new();
    // Told once that it was not done when it said so.
    let mut doubted = false;
    // Changes made: what, where.
    let mut changed: Vec<(Do, String)> = Vec::new();
    // The last press only opened a menu.
    let mut menu_open = false;
    macro_rules! end {
        ($end:expr) => {{
            done.retain(|d| !d.starts_with('('));
            return Outcome { done, end: $end, turns };
        }};
    }
    let Some(mut view) = look_until(desk, &task, 1_500, &|v| v.rows.len() > 1) else {
        end!(End::Cant("this window does not say what is in it".into()));
    };
    while turns < MAX_TURNS {
        match desk.heard() {
            Err(why) => end!(End::Stopped(why)),
            Ok(Some(more)) => task = format!("{task}. Also: {more}"),
            Ok(None) => {}
        }
        turns += 1;
        let q = question(&view, &task, &done);
        let mut messages = head.clone();
        messages.push(("user", &q));
        let t = Instant::now();
        let answer = match brain.answer(&messages) {
            Ok(a) => {
                note!("[plan] {} controls, thought {} ms: {}", view.rows.len(), t.elapsed().as_millis(), a.replace('\n', " / "));
                a
            }
            Err(why) => end!(End::Stopped(why)),
        };
        let (need, steps, verdict) = parse(&answer);
        if steps.is_empty() {
            match verdict {
                Verdict::Cant if finished(brain, &task, &done) => end!(End::Done),
                Verdict::Done if menu_open => {
                    menu_open = false;
                    done.push("(its menu is open now: press what the task needs in it)".into());
                    continue;
                }
                Verdict::Done => end!(End::Done),
                _ if !pushed_on && view.rows.iter().any(Row::leads_on) => {
                    pushed_on = true;
                    done.push(look_further(&view, &visited));
                    continue;
                }
                _ => end!(End::Cant(need)),
            }
        }
        // The same steps on the same screen again: it is going round in circles.
        let now = (view.text(), steps.clone());
        if asked.contains(&now) {
            if finished(brain, &task, &done) {
                end!(End::Done);
            }
            if pushed_on || !view.rows.iter().any(Row::leads_on) {
                end!(End::Cant(need));
            }
            pushed_on = true;
            done.push(look_further(&view, &visited));
            continue;
        }
        asked.push(now);

        let mut stale = false; // something was pressed since `view` was read
        let mut opened = false; // that something leads to another page
        let mut broke = false;
        let mut went: Option<String> = None;
        let mut searched: Option<(String, String)> = None;
        let acted_before = acted;
        for (i, step) in steps.iter().enumerate() {
            match desk.heard() {
                Err(why) => end!(End::Stopped(why)),
                Ok(Some(more)) => {
                    task = format!("{task}. Also: {more}");
                    broke = true;
                    break;
                }
                Ok(None) => {}
            }
            if stale {
                // What it wants next may still be on its way (a page opening).
                let old = view.clone();
                match look_until(desk, &task, 1_200, &|v| aim(step, v).is_some()) {
                    Some(v) => view = v,
                    None => end!(End::Cant("the window went away".into())),
                }
                stale = false;
                // The step was planned for the page before; on this one there may be a better.
                if opened
                    && ((aim(step, &old).is_some() && fresh_controls(&old, &view)) || unasked_choice(&old, &view, &steps[i..]))
                {
                    broke = true;
                    break;
                }
            }
            let Some((step, row)) = aim(step, &view).map(|(s, r)| (s, r.clone())) else {
                if step.what == Do::GoTo {
                    match desk.go_to(&step.name) {
                        Ok(line) => {
                            on_step(&line);
                            done.push(line);
                            acted += 1;
                            stale = true;
                            continue;
                        }
                        Err(Miss::Stop(why)) => end!(End::Stopped(why)),
                        Err(Miss::NoEffect(_)) => {}
                    }
                }
                note!("[plan] there is no \"{}\" here", step.name);
                // The end of the plan is not there any more: the page moved on, maybe all is done.
                if verdict == Verdict::Done && acted > acted_before && finished(brain, &task, &done) {
                    end!(End::Done);
                }
                done.push(format!("(there is no \"{}\" here)", step.name));
                broke = true;
                break;
            };
            if let Do::Turn(on) = step.what
                && row.on == Some(on)
            {
                done.push(format!("\"{}\" is {} already", row.name, if on { "on" } else { "off" }));
                continue;
            }
            if here.as_ref().is_some_and(|(name, at)| *name == row.name && *at == view) {
                done.push(format!("(this is \"{}\" already: use what is on it, or another page)", row.name));
                broke = true;
                break;
            }
            let mut step = step;
            if let Do::Type(text) = &step.what
                && means_nothing(text)
                && plain_words(&task).iter().any(|w| ["empty", "clear", "blank", "erase", "wipe", "remove", "delete"].contains(&w.as_str()))
            {
                step.what = Do::Clear;
            }
            if let Do::Type(text) = &step.what
                && made_up(text, &task, &view, row.tall)
            {
                done.push(format!("(\"{}\" was left alone: the task does not give those words)", row.name));
                broke = true;
                break;
            }
            if matches!(step.what, Do::Press | Do::Open) && not_asked_for(&row.name, &task) {
                if acted > 0 {
                    done.push(format!("left \"{}\" to you", row.name));
                    end!(End::Done);
                }
                end!(End::Stopped(format!("Stopped before \"{}\"", row.name)));
            }
            // One thing was asked for, and this very change was made already, on another page.
            let changes = matches!(step.what, Do::Set(_) | Do::Type(_)) || (row.kind == Kind::Button && !row.leads_on());
            let made = (step.what.clone(), row.name.clone());
            if changes && acted_before > 0 && changed.contains(&made) && !asks_for_several(&task) && finished(brain, &task, &done) {
                end!(End::Done);
            }
            let mut acted_on = desk.act(&step, &row);
            // "set Color to Banana", where Banana is a row of the list beside it
            if let (Err(Miss::NoEffect(_)), Do::Set(v)) = (&acted_on, &step.what)
                && let Some(other) = view.find(v, |r| matches!(r.kind, Kind::ListItem | Kind::Radio)).cloned()
            {
                acted_on = desk.act(&Step { what: Do::Press, name: other.name.clone() }, &other);
            }
            match acted_on {
                Ok(line) => {
                    on_step(&line);
                    done.push(line);
                    acted += 1;
                    // Typing changes nothing else that the next step could trip over.
                    if changes {
                        changed.push(made);
                    }
                    searched = match &step.what {
                        Do::Type(t) if is_search(&row.name) => Some((row.name.clone(), t.clone())),
                        _ => None,
                    };
                    menu_open = is_top_menu(&row, &view);
                    went = matches!(row.kind, Kind::Link | Kind::Tab | Kind::TreeItem).then(|| row.name.clone());
                    opened = matches!(row.kind, Kind::Link | Kind::ListItem | Kind::TreeItem | Kind::Tab);
                    // A search box changes the list as it is typed in.
                    stale = searched.is_some() || !matches!(step.what, Do::Type(_) | Do::Clear);
                }
                Err(Miss::Stop(why)) => end!(End::Stopped(why)),
                Err(Miss::NoEffect(why)) => {
                    note!("[plan] {why}");
                    done.push(format!("({why})"));
                    broke = true;
                    break;
                }
            }
        }
        // Said to be done after pages were opened: looked over once, since "done" comes easily.
        if verdict == Verdict::Done && !broke {
            if doubted || !stale || !brain.can_say() || finished(brain, &task, &done) {
                end!(End::Done);
            }
            doubted = true;
            done.push("(that is not all of the task yet: do what is missing)".into());
        }
        let before = view.clone();
        // Give what was pressed a moment to show; a press that changes nothing costs it once.
        match look_until(desk, &task, if stale { 450 } else { 0 }, &|v| *v != before) {
            Some(v) => view = v,
            None => end!(End::Cant("the window went away".into())),
        }
        // A page is drawn in pieces: read until it says the same twice.
        if stale && view != before {
            // a browser tells of a new page in several goes, a tenth of a second apart
            let still = Duration::from_millis(if opened { 120 } else { 30 });
            let end = Instant::now() + Duration::from_millis(900);
            let mut since = Instant::now();
            while since.elapsed() < still && Instant::now() < end {
                desk.pause();
                match desk.look(&task) {
                    Some(v) if v == view => {}
                    Some(v) => (view, since) = (v, Instant::now()),
                    None => break,
                }
            }
        }
        if let Some((name, words)) = searched
            && found_nothing(&before, &view, &words)
        {
            done.push(format!("(\"{words}\" is not found: clear \"{name}\" and look through the whole list for a close name)"));
        }
        if stale {
            visited.extend(went.clone());
            here = went.map(|name| (name, view.clone()));
        }
    }
    end!(End::Cant("it was taking too many steps".into()))
}

/// The rows worth showing for `task`: what can be used now, in the window's own order; in a
/// window with more than [`MAX_ROWS`], those that share words with the task first.
pub fn rows_of(controls: &[Control], task: &str) -> Vec<Row> {
    const CHROME: &[&str] = &["minimize", "maximize", "restore", "restore down", "system", "system menu", "scroll up", "scroll down", "line up", "line down", "page up", "page down"];
    let asked: Vec<String> = plain_words(task).into_iter().filter(|w| w.len() > 2).collect();
    let fit = |c: &Control| {
        let words = plain_words(&c.name);
        asked.iter().filter(|a| words.iter().any(|w| w == *a || (a.len() > 3 && w.starts_with(a.as_str())))).count()
    };
    let listed = |k: Kind| matches!(k, Kind::ListItem | Kind::TreeItem);
    let mut picked: Vec<(usize, usize)> = controls
        .iter()
        .enumerate()
        .filter(|(_, c)| !matches!(c.kind, Kind::List | Kind::Group) && c.enabled)
        .filter(|(_, c)| !(CHROME.contains(&normalize_name(&c.name).as_str())))
        .map(|(i, c)| (i, fit(c)))
        // A row scrolled out of its list is still there to pick, when the task speaks of it.
        .filter(|&(i, f)| controls[i].visible || (f > 0 && listed(controls[i].kind)))
        .collect();
    if picked.len() > MAX_ROWS {
        let weight = |i: usize| match controls[i].kind {
            Kind::Text | Kind::Combo | Kind::Check | Kind::Radio | Kind::Tab | Kind::MenuItem => 2,
            Kind::Button => 1,
            _ => 0,
        };
        picked.sort_by_key(|&(i, f)| (std::cmp::Reverse(f), std::cmp::Reverse(weight(i)), i));
        picked.truncate(MAX_ROWS);
        picked.sort_by_key(|&(i, _)| i);
    }
    let mut out: Vec<Row> = Vec::with_capacity(picked.len());
    for (i, _) in picked {
        let c = &controls[i];
        let base = if c.name.is_empty() { "text box".to_string() } else { clip(&c.name.replace(['"', '\r', '\n'], " "), 70) };
        let twin = out.iter().filter(|r| r.name == base || r.name.strip_prefix(&base).is_some_and(|t| t.starts_with(" ("))).count();
        out.push(Row {
            name: if twin == 0 { base } else { format!("{base} ({})", twin + 1) },
            kind: c.kind,
            toggles: c.toggles,
            on: c.on,
            value: c.value.clone(),
            choices: if c.kind == Kind::Combo { choices_of(controls, i) } else { Vec::new() },
            tall: c.kind == Kind::Text && c.rect.h() > TALL,
            at: i,
        });
    }
    out
}

/// The choices of the drop-down at `i`: a classic one is asked, a web page lists them hidden
/// right after it.
fn choices_of(controls: &[Control], i: usize) -> Vec<String> {
    if let Some(items) = controls[i].combo_items() {
        return items;
    }
    controls[i + 1..]
        .iter()
        .take_while(|c| !c.visible && matches!(c.kind, Kind::ListItem | Kind::List))
        .filter(|c| c.kind == Kind::ListItem)
        .map(|c| c.name.clone())
        .take(60)
        .collect()
}

/// The real desktop.
pub struct WinDesk<'a> {
    /// Work in this window and no other, wherever it is; `None` = whichever is in front.
    pub window: Option<isize>,
    pub takeover: &'a TakeoverHandle,
    pub extra_private: &'a [String],
    pub dry_run: bool,
    /// Pointer and keys for the controls that offer no other way. `None`: there are none to use
    /// (a window that is not in front).
    pub hands: Option<&'a mut dyn FnMut(Hand) -> Result<(), String>>,
    pub steer: &'a mut dyn FnMut() -> Result<Option<String>, String>,
    snap: Option<Snapshot>,
    checked: Option<Instant>,
}

/// What the pointer and the keyboard are asked for.
pub enum Hand {
    Click { x: i32, y: i32, count: u32 },
    Type(String),
    Keys(&'static str),
}

impl<'a> WinDesk<'a> {
    pub fn new(
        window: Option<isize>,
        takeover: &'a TakeoverHandle,
        extra_private: &'a [String],
        dry_run: bool,
        hands: Option<&'a mut dyn FnMut(Hand) -> Result<(), String>>,
        steer: &'a mut dyn FnMut() -> Result<Option<String>, String>,
    ) -> Self {
        Self { window, takeover, extra_private, dry_run, hands, steer, snap: None, checked: None }
    }

    /// The ways that leave the pointer alone, then the pointer.
    fn press_it(&mut self, c: &mut Control, open: bool) -> Result<(), Miss> {
        let count = if open { 2 } else { 1 };
        // An old list takes `Select` without telling its window: a click it does tell about.
        if c.kind == Kind::ListItem && c.post_click(self.snap.as_ref().map_or(0, |s| s.hwnd), count) {
            return Ok(());
        }
        if (if open { c.open() } else { c.press() }) || c.post_click(self.snap.as_ref().map_or(0, |s| s.hwnd), count) {
            return Ok(());
        }
        self.click(c, count)
    }

    fn hand(&mut self, h: Hand) -> Result<(), Miss> {
        match self.hands.as_mut() {
            Some(f) => f(h).map_err(Miss::Stop),
            None => Err(Miss::NoEffect("that did nothing".into())),
        }
    }

    fn click(&mut self, c: &mut Control, count: u32) -> Result<(), Miss> {
        if !c.visible {
            c.scroll_into_view();
            c.refresh();
        }
        if !c.visible {
            return Err(Miss::NoEffect(format!("\"{}\" can't be reached", c.name)));
        }
        let (x, y) = c.center();
        self.hand(Hand::Click { x, y, count })
    }

    fn type_into(&mut self, c: &mut Control, text: &str) -> Result<(), Miss> {
        // A page of writing that is already there is added to, never replaced.
        let held = c.text().unwrap_or_default();
        let tall = c.rect.h() > TALL && !held.trim().is_empty();
        let want = if tall { format!("{}\r\n{text}", held.trim_end()) } else { text.to_string() };
        if c.set_text(&want) {
            return Ok(());
        }
        if self.hands.is_none() {
            return Err(Miss::NoEffect(format!("\"{}\" can't be typed in", c.name)));
        }
        if !c.focus() || !c.has_focus() {
            self.click(c, 1)?;
        }
        self.hand(Hand::Keys(if tall { "ctrl+end" } else { "ctrl+a" }))?;
        self.hand(Hand::Type(if tall { format!("\n{text}") } else { text.to_string() }))
    }

    /// Open the drop-down and pick `want`; what was picked, or what there is to pick from.
    fn pick(&mut self, c: &mut Control, want: &str) -> Result<String, Miss> {
        if let Some(items) = c.combo_items() {
            return match which(want, items.iter().map(String::as_str)) {
                Some(i) if c.combo_pick(i) => Ok(items[i].clone()),
                Some(_) => Err(Miss::NoEffect(format!("\"{}\" did not change", c.name))),
                None => Err(Miss::NoEffect(format!("\"{}\" has no {want}, only: {}", c.name, items[..items.len().min(14)].join(", ")))),
            };
        }
        let read = Read { window: self.window, state: false };
        let had: Vec<String> = controls::read(read, self.extra_private)
            .map(|s| s.controls.iter().filter(|c| c.visible).map(|c| c.name.clone()).collect())
            .unwrap_or_default();
        if !c.expand() {
            self.click(c, 1)?;
        }
        let end = Instant::now() + Duration::from_millis(900);
        let mut offered: Vec<String> = Vec::new();
        while Instant::now() < end {
            let Some(snap) = controls::read(read, self.extra_private) else { break };
            let options: Vec<&Control> = snap
                .controls
                .iter()
                .filter(|o| matches!(o.kind, Kind::ListItem | Kind::MenuItem | Kind::Radio) && (inside(c, o) || !had.contains(&o.name)))
                .collect();
            if let Some(o) = which(want, options.iter().map(|o| o.name.as_str())).map(|i| options[i]) {
                let name = o.name.clone();
                if !(o.select() || o.invoke() || o.default_action()) {
                    let mut o = o.clone();
                    self.click(&mut o, 1)?;
                }
                c.collapse();
                return Ok(name);
            }
            offered = options.iter().map(|o| o.name.clone()).take(14).collect();
            if !offered.is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        c.collapse();
        if offered.is_empty() && c.set_text(want) {
            return Ok(want.to_string());
        }
        Err(Miss::NoEffect(format!("\"{}\" has no {want}, only: {}", c.name, offered.join(", "))))
    }
}

/// `o` is one of the drop-down's own options: right under or over it, about as wide.
fn inside(combo: &Control, o: &Control) -> bool {
    let (a, b) = (combo.rect, o.rect);
    b.l >= a.l - 24 && b.r <= a.r + 24 && b.w() > 2
}

impl Desk for WinDesk<'_> {
    fn look(&mut self, task: &str) -> Option<View> {
        let t = Instant::now();
        let snap = controls::read(Read { window: self.window, state: true }, self.extra_private)?;
        let read_ms = t.elapsed().as_millis();
        if read_ms > 150 {
            note!("[plan] reading {} controls took {read_ms} ms", snap.controls.len());
        }
        let others = if self.window.is_some() {
            Vec::new()
        } else {
            let words = plain_words(task);
            ground::list_windows(self.extra_private)
                .into_iter()
                .filter(|w| w.hwnd != snap.hwnd)
                .filter(|w| {
                    let own = plain_words(&format!("{} {}", w.title, w.process.trim_end_matches(".exe")));
                    words.iter().any(|x| x.len() > 3 && own.contains(x))
                })
                .map(|w| clip(&w.title.replace('"', " "), 60))
                .take(5)
                .collect()
        };
        let rows = rows_of(&snap.controls, task);
        // A label beside its box says what the box's name does.
        let texts = snap
            .texts
            .iter()
            .filter(|t| !rows.iter().any(|r| r.name.eq_ignore_ascii_case(t.trim_end_matches(':'))))
            .take(MAX_TEXTS)
            .map(|t| clip(&t.replace(['\r', '\n', '|'], " "), 50))
            .collect();
        let view = View { title: clip(&snap.title, 80), rows, page: clip(&snap.headings.join(", "), 80), texts, others };
        self.snap = Some(snap);
        Some(view)
    }

    fn act(&mut self, step: &Step, row: &Row) -> Result<String, Miss> {
        let Some((mut c, title)) = self.snap.as_ref().and_then(|s| Some((s.controls.get(row.at)?.clone(), s.title.clone()))) else {
            return Err(Miss::NoEffect(format!("\"{}\" is gone", row.name)));
        };
        let name = &row.name;
        if matches!(step.what, Do::Press | Do::Open) {
            crate::gate::confirm_high_stakes(&c.name, &title, self.takeover).map_err(Miss::Stop)?;
        }
        let said = match &step.what {
            Do::Press | Do::GoTo => format!("pressed \"{name}\""),
            Do::Open => format!("opened \"{name}\""),
            Do::Turn(on) => format!("turned {} \"{name}\"", if *on { "on" } else { "off" }),
            Do::Type(t) => format!("typed \"{}\" in \"{name}\"", clip(t, 80)),
            Do::Clear => format!("cleared \"{name}\""),
            Do::Enter => format!("pressed Enter in \"{name}\""),
            Do::Set(v) => format!("set \"{name}\" to {v}"),
        };
        if self.dry_run {
            return Ok(said);
        }
        match &step.what {
            Do::Press | Do::GoTo => {
                self.press_it(&mut c, false)?;
            }
            Do::Open => self.press_it(&mut c, true)?,
            Do::Turn(on) => {
                if !c.toggle() && !c.press() {
                    self.click(&mut c, 1)?;
                }
                let end = Instant::now() + Duration::from_millis(250);
                while c.checked().is_some_and(|now| now != *on) {
                    if Instant::now() >= end {
                        return Err(Miss::NoEffect(format!("\"{name}\" did not change")));
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
            Do::Type(text) => self.type_into(&mut c, text)?,
            Do::Clear => {
                if !c.set_text("") {
                    if self.hands.is_none() || (!c.focus() && !c.has_focus()) {
                        return Err(Miss::NoEffect(format!("\"{name}\" can't be cleared")));
                    }
                    self.hand(Hand::Keys("ctrl+a"))?;
                    self.hand(Hand::Keys("delete"))?;
                }
            }
            Do::Enter => {
                if self.hands.is_none() {
                    return Err(Miss::NoEffect("Enter can't be pressed in a window that is not in front".into()));
                }
                if !c.focus() || !c.has_focus() {
                    self.click(&mut c, 1)?;
                }
                self.hand(Hand::Keys("enter"))?;
            }
            Do::Set(v) => {
                let picked = self.pick(&mut c, v)?;
                return Ok(format!("set \"{name}\" to {picked}"));
            }
        }
        Ok(said)
    }

    fn go_to(&mut self, name: &str) -> Result<String, Miss> {
        if self.window.is_some() {
            return Err(Miss::NoEffect("no other window here".into()));
        }
        let Some(w) = ground::find_window_to_focus(name, self.extra_private) else {
            return Err(Miss::NoEffect(format!("no window \"{name}\"")));
        };
        if !self.dry_run && !ground::bring_to_front(w.h()) {
            return Err(Miss::NoEffect(format!("\"{name}\" did not come to the front")));
        }
        Ok(format!("went to \"{}\"", clip(&w.title, 60)))
    }

    fn heard(&mut self) -> Result<Option<String>, String> {
        if self.takeover.is_killed() {
            return Err("stopped by user (double-Esc)".into());
        }
        if self.takeover.is_paused() {
            return Err(format!("paused: {}", self.takeover.reason().unwrap_or_else(|| "user took over".into())));
        }
        // Asked now and then: each is a look at the whole desktop.
        if self.checked.is_none_or(|t| t.elapsed() > Duration::from_millis(700)) {
            self.checked = Some(Instant::now());
            if crate::capture::is_session_locked() {
                return Err("the PC is locked".into());
            }
            if crate::capture::is_fullscreen_game() {
                return Err("a game is in front".into());
            }
        }
        (self.steer)()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    fn row(kind: Kind, name: &str) -> Row {
        Row { name: name.into(), kind, toggles: kind == Kind::Check, on: (kind == Kind::Check).then_some(false), value: None, choices: vec![], tall: false, at: 0 }
    }

    fn press(name: &str) -> Step {
        Step { what: Do::Press, name: name.into() }
    }

    /// Pages of rows; pressing a row named like a page goes to it.
    struct Fake {
        page: &'static str,
        pages: Vec<(&'static str, Vec<Row>)>,
        log: Vec<String>,
        steer: VecDeque<&'static str>,
    }

    impl Fake {
        fn new(pages: Vec<(&'static str, Vec<Row>)>) -> Self {
            Self { page: pages[0].0, pages, log: vec![], steer: VecDeque::new() }
        }
    }

    impl Desk for Fake {
        fn look(&mut self, _: &str) -> Option<View> {
            let rows = self.pages.iter().find(|p| p.0 == self.page)?.1.clone();
            Some(View { title: self.page.into(), rows, page: String::new(), texts: vec![], others: vec![] })
        }
        fn act(&mut self, step: &Step, row: &Row) -> Result<String, Miss> {
            let line = format!("{:?} {}", step.what, row.name);
            self.log.push(line.clone());
            if let Do::Turn(on) = step.what {
                for (_, rows) in &mut self.pages {
                    rows.iter_mut().filter(|r| r.name == row.name).for_each(|r| r.on = Some(on));
                }
            }
            if let Some(p) = self.pages.iter().find(|p| p.0 == row.name) {
                self.page = p.0;
            }
            Ok(line)
        }
        fn go_to(&mut self, _: &str) -> Result<String, Miss> {
            Err(Miss::NoEffect("none".into()))
        }
        fn heard(&mut self) -> Result<Option<String>, String> {
            match self.steer.pop_front() {
                Some("stop") => Err("stopped by user".into()),
                Some("") | None => Ok(None),
                Some(s) => Ok(Some(s.into())),
            }
        }
        fn pause(&mut self) {}
    }

    /// Its answers; "yes" and "no" among them are for [`finished`].
    struct Script(VecDeque<&'static str>, Vec<String>);
    impl Brain for Script {
        fn can_say(&self) -> bool {
            matches!(self.0.front(), Some(&("yes" | "no")))
        }
        fn says_yes(&mut self, _: &[(&str, &str)]) -> Option<bool> {
            let word = self.0.front().copied().filter(|a| ["yes", "no"].contains(a))?;
            self.0.pop_front();
            Some(word == "yes")
        }
        fn answer(&mut self, messages: &[(&str, &str)]) -> Result<String, String> {
            self.1.push(messages.last().unwrap().1.to_string());
            self.0.pop_front().map(str::to_string).ok_or_else(|| "asked too often".into())
        }
    }

    fn go(task: &str, desk: &mut Fake, answers: &[&'static str]) -> (Outcome, Vec<String>) {
        let mut brain = Script(answers.iter().copied().collect(), vec![]);
        let out = run(task, desk, &mut brain, &mut |_| {});
        (out, brain.1)
    }

    #[test]
    fn answers_are_read_line_by_line() {
        let (need, steps, end) = parse(
            "need: name and city\ntype in \"Name\": \"Bob Hale\"\nset \"Country\" to Norway\nturn off \"Gift wrap\"\nopen \"a.txt\"\npress \"Save\"\ndone",
        );
        assert_eq!(need, "name and city");
        assert_eq!(end, Verdict::Done);
        let s = |what, name: &str| Step { what, name: name.into() };
        assert_eq!(
            steps,
            [
                s(Do::Type("Bob Hale".into()), "Name"),
                s(Do::Set("Norway".into()), "Country"),
                s(Do::Turn(false), "Gift wrap"),
                s(Do::Open, "a.txt"),
                press("Save")
            ]
        );
        assert_eq!(parse("need: x\ncant").2, Verdict::Cant);
        assert_eq!(parse("need: x\npress \"A\"\npress \"A\"\npress \"A\"\npress \"A\"").1.len(), 2);
        assert!(parse("nonsense\npress nothing\nset \"A\" to ").1.is_empty());
    }

    #[test]
    fn one_answer_goes_through_a_menu_that_was_not_open_yet() {
        let mut d = Fake::new(vec![
            ("Doc", vec![row(Kind::MenuItem, "File")]),
            ("File", vec![row(Kind::MenuItem, "File"), row(Kind::MenuItem, "Print...")]),
        ]);
        let (out, asked) = go("print this", &mut d, &["need: print\npress \"File\"\npress \"Print\"\ndone"]);
        assert_eq!(out.end, End::Done);
        assert_eq!(d.log, ["Press File", "Press Print..."]);
        assert_eq!(asked.len(), 1, "one question for both");
    }

    #[test]
    fn it_looks_behind_a_page_once_before_giving_up() {
        let pages = || vec![("Shop", vec![row(Kind::Link, "Orders"), row(Kind::Link, "Help")]), ("Orders", vec![row(Kind::Button, "Cancel 1038")])];
        let mut d = Fake::new(pages());
        let (out, asked) = go("cancel the webcam", &mut d, &["need: cancel\ncant", "need: orders\npress \"Orders\"\npress \"Cancel 1038\"\ndone"]);
        assert_eq!((out.end, out.done.len()), (End::Done, 2));
        assert!(asked[1].contains("Not looked at yet: Orders, Help."));
        let (out, asked) = go("fly to Oslo", &mut Fake::new(pages()), &["need: flights\ncant", "need: flights\ncant"]);
        assert_eq!((out.end, out.done.len(), asked.len()), (End::Cant("flights".into()), 0, 2));
    }

    #[test]
    fn a_new_page_is_read_before_an_old_step_runs_on_it() {
        let search = || row(Kind::Text, "Search");
        let mut d = Fake::new(vec![
            ("Shop", vec![row(Kind::Link, "Bottle"), search()]),
            ("Bottle", vec![search(), row(Kind::Text, "Quantity"), row(Kind::Button, "Add")]),
        ]);
        let answers = ["need: two\npress \"Bottle\"\ntype in \"Search\": two\ndone", "need: 2\ntype in \"Quantity\": 2\npress \"Add\"\ndone"];
        let (out, _) = go("add two bottles", &mut d, &answers);
        assert_eq!(out.end, End::Done);
        assert_eq!(d.log, ["Press Bottle", "Type(\"2\") Quantity", "Press Add"]);
    }

    #[test]
    fn an_open_menu_is_not_the_end_of_it() {
        let bar = || vec![row(Kind::MenuItem, "File"), row(Kind::MenuItem, "View")];
        let mut open = bar();
        open.push(row(Kind::MenuItem, "Zoom out"));
        let mut d = Fake::new(vec![("Doc", bar()), ("View", open)]);
        let (out, asked) = go("zoom out", &mut d, &["need: zoom out\npress \"View\"", "need: nothing\ndone", "need: zoom out\npress \"Zoom out\"\ndone"]);
        assert_eq!((out.end, d.log.len()), (End::Done, 2));
        assert!(asked[2].contains("its menu is open now"));
    }

    #[test]
    fn a_choice_on_the_new_page_is_thought_about() {
        let mut d = Fake::new(vec![
            ("Shop", vec![row(Kind::Link, "Bottle")]),
            ("Bottle", vec![row(Kind::Combo, "Color"), row(Kind::Text, "Quantity"), row(Kind::Button, "Add")]),
        ]);
        let first = "need: two steel\npress \"Bottle\"\ntype in \"Quantity\": 2\npress \"Add\"\ndone";
        let second = "need: steel, 2\nset \"Color\" to Steel\ntype in \"Quantity\": 2\npress \"Add\"\ndone";
        let (out, asked) = go("add two steel bottles", &mut d, &[first, second]);
        assert_eq!((out.end, asked.len(), d.log.len()), (End::Done, 2, 4));
        // planned with the choice in it: no second question
        let mut d = Fake::new(vec![("Shop", vec![row(Kind::Link, "Bottle")]), ("Bottle", vec![row(Kind::Combo, "Color"), row(Kind::Button, "Add")])]);
        let (out, asked) = go("add a steel bottle", &mut d, &["need: it\npress \"Bottle\"\nset \"Color\" to Steel\npress \"Add\"\ndone"]);
        assert_eq!((out.end, asked.len(), d.log.len()), (End::Done, 1, 3));
    }

    #[test]
    fn a_page_that_is_open_is_not_opened_again() {
        let mut d = Fake::new(vec![
            ("Shop", vec![row(Kind::Link, "Cart")]),
            ("Cart", vec![row(Kind::Link, "Cart"), row(Kind::Button, "Check out")]),
        ]);
        let (out, asked) = go("check out", &mut d, &["need: cart\npress \"Cart\"", "need: cart\npress \"Cart\"", "need: it\npress \"Check out\"\ndone"]);
        assert_eq!((out.end, d.log.len()), (End::Done, 2));
        assert!(asked[2].contains("this is \"Cart\" already"));
    }

    #[test]
    fn a_box_to_be_emptied_is_emptied_however_that_is_written() {
        for said in ["0", "(leave blank)", "empty", "\"\""] {
            let mut d = Fake::new(vec![("F", vec![row(Kind::Text, "Amount")])]);
            let answer: &'static str = Box::leak(format!("need: it\ntype in \"Amount\": {said}\ndone").into_boxed_str());
            let (out, _) = go("empty the amount", &mut d, &[answer]);
            assert_eq!((out.end, d.log), (End::Done, vec!["Clear Amount".to_string()]), "{said}");
        }
    }

    #[test]
    fn a_page_that_moved_on_by_itself_is_the_end_of_it() {
        // moving the mail closes it: "Back" is gone, and so is the reason to look for more
        let pages = || {
            vec![
                ("Mail", vec![row(Kind::Link, "Trip"), row(Kind::Link, "Budget")]),
                ("Trip", vec![row(Kind::Radio, "Mail"), row(Kind::Button, "Back")]),
            ]
        };
        let open_and_move = "need: move\npress \"Trip\"\npress \"Mail\"\npress \"Back\"\ndone";
        let mut d = Fake::new(pages());
        let (out, asked) = go("move the trip to the mail folder", &mut d, &[open_and_move, "yes"]);
        assert_eq!((out.end, asked.len()), (End::Done, 1));
        assert_eq!(d.log, ["Press Trip", "Press Mail"]);
        // and with a part still missing it goes on
        let (out, asked) = go("move the trip", &mut Fake::new(pages()), &[open_and_move, "no", "need: rest\ncant", "yes"]);
        assert_eq!((out.end, asked.len()), (End::Done, 2));
    }

    #[test]
    fn done_is_doubted_once() {
        let pages = || vec![("Shop", vec![row(Kind::Link, "Cart"), row(Kind::Link, "Orders")]), ("Cart", vec![row(Kind::Link, "Orders")]), ("Orders", vec![row(Kind::Button, "Cancel 1038")])];
        let mut d = Fake::new(pages());
        let (out, asked) = go("cancel it", &mut d, &["need: cart\npress \"Cart\"\ndone", "no", "need: orders\npress \"Orders\"\npress \"Cancel 1038\"\ndone"]);
        assert_eq!((out.end, d.log.len()), (End::Done, 3));
        assert!(asked[1].contains("not all of the task yet"));
    }

    #[test]
    fn one_change_is_not_made_twice_unless_asked() {
        let pages = || vec![("Mail", vec![row(Kind::Link, "Other"), row(Kind::Button, "Archive")]), ("Other", vec![row(Kind::Button, "Archive")])];
        let steps = ["need: it\npress \"Archive\"", "need: it\npress \"Other\"\npress \"Archive\"\ndone", "yes"];
        let mut d = Fake::new(pages());
        assert_eq!(go("archive the trip", &mut d, &steps).0.end, End::Done);
        assert_eq!(d.log, ["Press Archive", "Press Other"]);
        let mut d = Fake::new(pages());
        assert_eq!(go("archive both", &mut d, &steps).0.end, End::Done);
        assert_eq!(d.log.len(), 3);
    }

    #[test]
    fn an_empty_search_is_said() {
        let view = |names: &[&str]| View { rows: names.iter().map(|n| row(Kind::Link, n)).collect(), ..View::default() };
        let all = view(&["Cart", "Wireless mouse", "Desk lamp"]);
        assert!(found_nothing(&all, &view(&["Cart"]), "white mouse"));
        assert!(!found_nothing(&all, &view(&["Cart", "Wireless mouse"]), "mouse"));
        assert!(!found_nothing(&all, &all, "sofa"));
    }

    #[test]
    fn a_name_that_is_not_there_is_never_swapped_for_another() {
        let mut d = Fake::new(vec![("Paint", vec![row(Kind::Button, "Red"), row(Kind::Button, "Blue")])]);
        let (out, asked) = go("undo", &mut d, &["need: undo\npress \"Undo\"\ndone", "need: undo\ncant"]);
        assert_eq!(out.end, End::Cant("undo".into()));
        assert!(d.log.is_empty() && out.done.is_empty());
        assert!(asked[1].contains("there is no \"Undo\" here"));
    }

    #[test]
    fn what_can_not_be_taken_back_needs_the_task_to_ask_for_it() {
        assert!(not_asked_for("Send", "open the draft to Bob"));
        assert!(!not_asked_for("Send", "email Bob that I am late"));
        assert!(!not_asked_for("Send", "tell Bob I am late"));
        assert!(!not_asked_for("Send", "write a message to Bob and send it"));
        assert!(not_asked_for("Send", "read my mail"));
        assert!(not_asked_for("Delete", "open the invoice"));
        assert!(not_asked_for("Clear finished", "I have watered the plants"));
        assert!(!not_asked_for("Clear finished", "throw out the tasks that are done"));
        assert!(!not_asked_for("Clear form", "start over"));
        assert!(!not_asked_for("Delete", "get rid of the invoice"));
        assert!(!not_asked_for("Delete event", "cancel the dentist"));
        assert!(not_asked_for("Place order", "fill in my name"));
        assert!(!not_asked_for("Place order", "order a lamp"));
        assert!(not_asked_for("Place order", "cancel the webcam order"));
        assert!(!not_asked_for("Save", "fill in my name"));
        let mut d = Fake::new(vec![("Mail", vec![row(Kind::Text, "To"), row(Kind::Button, "Send")])]);
        let (out, _) = go("put Bob in the To box", &mut d, &["need: to\ntype in \"To\": Bob\npress \"Send\"\ndone"]);
        assert_eq!((out.end, out.done.last().map(String::as_str)), (End::Done, Some("left \"Send\" to you")));
        let (out, _) = go("read my mail", &mut d, &["need: mail\npress \"Send\""]);
        assert_eq!(out.end, End::Stopped("Stopped before \"Send\"".into()));
        assert_eq!(d.log, ["Type(\"Bob\") To"]);
    }

    #[test]
    fn addresses_and_numbers_are_never_invented() {
        let v = View { title: "Form".into(), rows: vec![Row { value: Some("call 555-0100".into()), ..row(Kind::Text, "Notes") }], page: String::new(), texts: vec![], others: vec![] };
        let up = |text: &str, task: &str| made_up(text, task, &v, false);
        assert!(up("ann.lee@example.com", "order for Ann Lee"));
        assert!(!up("ann@lee.com", "email ann@lee.com"));
        assert!(up("1234567", "order for Ann"));
        assert!(!up("907-555-0142", "my number is 907 555 0142"));
        assert!(!up("555-0100", "copy the number"));
        assert!(!up("I will be 10 minutes late", "tell Bob I am late"));
        assert!(!up("2", "two nights"));
        assert!(up("0", "empty the amount"));
        assert!(up("Kim", "remember who I am"));
        assert!(up("(leave blank)", "leave the name blank"));
        assert!(!made_up("You are the best", "write mom something nice", &v, true));
        assert!(!up("Request for Monday off", "ask for monday off"));
    }

    #[test]
    fn a_switch_already_as_wanted_is_left_alone() {
        let mut on = row(Kind::Check, "Wi-Fi");
        on.on = Some(true);
        let mut d = Fake::new(vec![("Net", vec![on, row(Kind::Check, "Airplane mode")])]);
        let (out, _) = go("wifi and airplane mode on", &mut d, &["need: both\nturn on \"Wi-Fi\"\npress \"Airplane mode\"\ndone"]);
        assert_eq!(d.log, ["Turn(true) Airplane mode"]);
        assert_eq!(out.done.len(), 2);
    }

    #[test]
    fn it_stops_going_round_in_circles_and_when_told() {
        let mut d = Fake::new(vec![("X", vec![row(Kind::Button, "Sound")])]);
        let again = "need: jazz\npress \"Sound\"";
        let (out, asked) = go("play jazz", &mut d, &[again, again, again]);
        assert_eq!(out.end, End::Cant("jazz".into()));
        assert_eq!((asked.len(), d.log.len()), (2, 1));
        let mut d = Fake::new(vec![("X", vec![row(Kind::Button, "A"), row(Kind::Button, "B")])]);
        d.steer = ["", "", "stop"].into();
        let (out, _) = go("a then b", &mut d, &["need: both\npress \"A\"\npress \"B\"\ndone"]);
        assert_eq!((out.end, d.log.len()), (End::Stopped("stopped by user".into()), 1));
    }

    #[test]
    fn a_word_said_on_the_way_changes_the_task() {
        let mut d = Fake::new(vec![("X", vec![row(Kind::Button, "A"), row(Kind::Button, "B"), row(Kind::Button, "C")])]);
        d.steer = ["", "", "use C instead of B"].into();
        let (out, asked) = go("a then b", &mut d, &["need: both\npress \"A\"\npress \"B\"\ndone", "need: C\npress \"C\"\ndone"]);
        assert_eq!(out.end, End::Done);
        assert_eq!(d.log, ["Press A", "Press C"]);
        assert!(asked[1].contains("Task: a then b. Also: use C instead of B"));
    }

    #[test]
    fn slips_in_the_verb_are_forgiven() {
        let v = View { title: "F".into(), rows: vec![row(Kind::Radio, "Express"), row(Kind::Text, "City"), row(Kind::Check, "Gift wrap"), row(Kind::Combo, "Country")], page: String::new(), texts: vec![], others: vec![] };
        let aimed = |what: Do, name: &str| aim(&Step { what, name: name.into() }, &v).map(|(s, _)| (s.what, s.name));
        assert_eq!(aimed(Do::Set("Express".into()), "Shipping"), Some((Do::Press, "Express".into())));
        assert_eq!(aimed(Do::Turn(true), "Express"), Some((Do::Press, "Express".into())));
        assert_eq!(aimed(Do::Set("Oslo".into()), "City"), Some((Do::Type("Oslo".into()), "City".into())));
        assert_eq!(aimed(Do::Press, "gift wrap"), Some((Do::Turn(true), "Gift wrap".into())));
        assert_eq!(aimed(Do::Type("Norway".into()), "Country"), Some((Do::Set("Norway".into()), "Country".into())));
        assert_eq!(aimed(Do::Turn(false), "Express"), None);
    }

    #[test]
    fn names_shown_twice_are_told_apart_and_close_ones_found() {
        let v = View { title: "F".into(), rows: vec![row(Kind::Button, "Zoom in Ctrl+Plus"), row(Kind::Button, "Edit"), row(Kind::Button, "Edit (2)"), row(Kind::Button, "Editor")], page: String::new(), texts: vec![], others: vec![] };
        let name = |q: &str| v.find(q, |_| true).map(|r| r.name.clone());
        assert_eq!(name("Zoom in").as_deref(), Some("Zoom in Ctrl+Plus"));
        assert_eq!(name("Edit (2)").as_deref(), Some("Edit (2)"));
        assert_eq!(name("edit").as_deref(), Some("Edit"));
        assert_eq!(name("Zoom out"), None);
        assert_eq!(name("Z"), None);
    }

    #[test]
    fn the_prompt_file_is_whole_turns() {
        let p = preamble();
        assert_eq!(p[0].0, "system");
        assert!(!PROMPT.contains('\r'), "a checkout with Windows line ends would change what the model reads");
        assert!(p.len() > 9 && p[1..].chunks(2).all(|c| c[0].0 == "user" && c[1].0 == "assistant"));
        for c in p[1..].chunks(2) {
            let (_, steps, end) = parse(c[1].1);
            assert!(!steps.is_empty() || end != Verdict::More, "{}", c[1].1);
        }
    }
}

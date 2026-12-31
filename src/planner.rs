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
use crate::providers::{PlanSlot, VisionModelSession};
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

/// Compact ~200-token system prompt for fine-tuned Clippy Clappy LoRAs or `--short-prompt`,
/// skipping the ~2,500-token few-shot preamble for ~8x faster cold prefill.
const PROMPT_COMPACT: &str = "\
You work Windows apps from their listed controls. Write \"need: <what is left>\" on line 1, then steps one per line:\n\
press \"Name\" | open \"Name\" | turn on \"Name\" | turn off \"Name\" | set \"Name\" to Value | type in \"Name\": text | clear \"Name\" | enter in \"Name\" | note: words | go to \"Window\" | done | cant\n\
Rules: batch every step sure on this page; stop after opening an unseen page; use exact listed names; look behind tabs/menus/Account/Orders/Settings when missing; never invent names, emails, addresses or numbers; press Send/Order/Buy/Delete only when asked; note cross-window facts before leaving; end with done when finished.";

/// What an answer may look like. Any name is allowed: held to the names in the list, a model
/// that wants "Undo" before its menu is open presses whatever else is there.
pub const GRAMMAR: &str = r#"root ::= "need: " [^\n]+ "\n" ("done" | "cant" | step ("\n" step)* ("\ndone")?)
step ::= ("press " | "open " | "enter in " | "clear " | "go to " | "turn on " | "turn off ") nm | "set " nm " to " [^\n]+ | "type in " nm ": " [^\n]+ | "note: " [^\n]+
nm ::= "\"" [^"\n]+ "\"" "#;

/// A window longer than this shows the controls that fit the task best.
const MAX_ROWS: usize = 90;
const MAX_TURNS: usize = 14;
/// This many of a drop-down's choices are shown.
const MAX_CHOICES: usize = 12;
/// This many short texts of the window are shown.
const MAX_TEXTS: usize = 14;
/// This many things said in another window.
const MAX_FACTS: usize = 8;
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
    let said = session.plan_in(&messages, r#"root ::= "do" | "talk""#, PlanSlot::Check);
    matches!(said, Some(Ok(a)) if a.trim() == "do")
}

/// (role, text) messages that come before every question.
pub fn preamble() -> Vec<(&'static str, &'static str)> {
    preamble_for(false)
}

/// Full few-shot preamble for base models, or compact single-system prompt for fine-tuned models.
pub fn preamble_for(short: bool) -> Vec<(&'static str, &'static str)> {
    if short {
        vec![("system", PROMPT_COMPACT)]
    } else {
        examples(PROMPT)
    }
}

fn examples(text: &'static str) -> Vec<(&'static str, &'static str)> {
    let mut parts = text.split("\n### ");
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
    /// Keep these words for another window.
    Note,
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
        if let Some(words) = line.strip_prefix("note:").map(str::trim).filter(|w| !w.is_empty()) {
            steps.push(Step { what: Do::Note, name: words.trim_matches('"').to_string() });
            continue;
        }
        let Some((verb, rest)) = line.split_once(" \"") else { continue };
        let Some((name, tail)) = rest.split_once('"') else { continue };
        // "Dark" (if there is one): what is in the quotes.
        let plain = |s: &str| {
            let s = s.trim();
            match s.strip_prefix('"').and_then(|t| t.split_once('"')) {
                Some((held, after)) if after.trim_start().starts_with('(') => held.trim().to_string(),
                _ => s.trim_matches('"').trim().to_string(),
            }
        };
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
        let often = steps.iter().filter(|s| **s == step).count();
        // or over two: A, B, A, B, ...
        let n = steps.len();
        if n >= 4 && steps[n - 2] == step && steps[n - 4] == step && steps[n - 1] == steps[n - 3] {
            steps.truncate(n - 2);
            break;
        }
        if again < 2 && often < 4 && steps.len() < 24 {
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
        let beside = match (self.kind, &self.value) {
            (Kind::Link | Kind::ListItem, Some(v)) => format!(": {}", clip(&v.replace(['\r', '\n', '|'], " "), 50)),
            _ => String::new(),
        };
        format!("{kind} \"{}\"{state}{beside}", self.name)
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
    /// Other windows to go to: the title, and what is in it as far as that is known, for reading
    /// after the title: " (Shop, Cart). It says: Total: $79".
    pub others: Vec<(String, String)>,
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
            out.push_str(&self.others.iter().map(|(w, has)| format!("\"{w}\"{has}")).collect::<Vec<_>>().join("\n"));
        }
        out
    }

    /// The page, for saying where something was.
    fn place(&self) -> String {
        if self.page.is_empty() { format!("\"{}\"", self.title) } else { format!("the page \"{}\" of \"{}\"", self.page, self.title) }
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
        // "Remove" is "Delete event", "Add to basket" is "Add to cart"
        .or_else(|| {
            let (q, words): (Vec<&str>, Vec<Vec<&str>>) = (q.iter().map(|w| same_word(w)).collect(), words.iter().map(|n| n.iter().map(|w| same_word(w)).collect()).collect());
            let one = |test: &dyn Fn(&Vec<&str>) -> bool| {
                let mut hits = (0..words.len()).filter(|&i| test(&words[i]));
                hits.next().filter(|_| hits.next().is_none())
            };
            one(&|n| *n == q).or_else(|| one(&|n| n.starts_with(&q)))
        })
        // "Move to folder" is "Move to"
        .or_else(|| only(&|n| n.len() > 1 && q.len() > n.len() && q.starts_with(n)))
        // "Offer emails" is "Email me offers"
        .or_else(|| {
            let q = stems(name);
            let mut hits = (0..names.len()).filter(|&i| q.len() > 1 && { let n = stems(names[i]); q.iter().all(|w| n.contains(w)) });
            hits.next().filter(|_| hits.next().is_none())
        })
}

/// What apps call the same thing in different words.
fn same_word(w: &str) -> &str {
    const SAME: &[&[&str]] = &[
        &["delete", "remove", "erase", "trash"],
        &["cart", "basket", "bag"],
        &["settings", "preferences", "options"],
        &["save", "store"],
        &["color", "colour"],
        &["mail", "email", "e-mail"],
        &["photo", "picture", "image"],
        &["log", "sign"],
        &["search", "find"],
    ];
    SAME.iter().find(|set| set.contains(&w)).map_or(w, |set| set[0])
}

fn plain_words(s: &str) -> Vec<String> {
    normalize_name(s)
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

/// The question for one turn.
pub fn question(view: &View, task: &str, done: &[String], read: &str) -> String {
    let so_far = if done.is_empty() {
        "Nothing is done yet.".to_string()
    } else {
        format!("Already done, in order: {}\nWhat is left of the task, from here?", done.join("; "))
    };
    format!("{}{read}\n\nTask: {task}\n{so_far}", view.text())
}

/// Presses that can't be taken back, and the words that ask for them. Pressed only when the
/// task has one of the words; the spending ones ask the user as well (`gate`).
const WEIGHTY: &[(&[&str], &[&str])] = &[
    (&["send", "send now", "post", "publish", "tweet", "share", "submit", "reply all"],
     &["send", "post", "publish", "tweet", "share", "submit", "email", "mail", "reply", "message", "text", "tell", "forward", "write", "answer", "ask", "know", "inform", "notify", "remind", "invite"]),
    // Any label that begins so: "Clear finished", "Remove from cart", "Delete event".
    (&["delete *", "remove *", "erase *", "empty *", "clear *", "uninstall *", "discard *", "don't save", "format *", "move to trash"],
     &["delete", "remove", "erase", "empty", "uninstall", "discard", "clear", "trash", "bin", "cancel", "rid", "clean", "without", "format", "don't",
       "dont", "reset", "drop", "throw", "toss", "forget", "take", "over", "fresh", "blank", "wipe", "undo", "off"]),
    // "Cancel" alone only closes a box; "Cancel order 1038" does not.
    (&["cancel +", "withdraw *", "unsubscribe *", "close account"],
     &["cancel", "undo", "stop", "withdraw", "refund", "unsubscribe", "drop", "call", "off", "don't", "dont", "delete", "remove", "end", "close", "rid", "scrap", "skip"]),
    (&["reset", "factory reset", "restore defaults", "reset this pc"], &["reset", "restore", "default", "defaults"]),
    (&["sign out", "log out", "shut down", "restart", "restart now"],
     &["sign", "log", "shut", "restart", "reboot", "off", "out"]),
    (&["place order", "buy", "buy now", "pay", "pay now", "order now", "subscribe", "confirm order", "place your order"],
     &["order", "buy", "pay", "purchase", "check", "checkout", "subscribe", "newsletter", "sign"]),
];

/// `label` can't be taken back and nothing in the task asks for it.
pub fn not_asked_for(label: &str, task: &str) -> bool {
    let l = plain_words(label).join(" ");
    let fits = |x: &str| match (x.strip_suffix(" *"), x.strip_suffix(" +")) {
        (Some(first), _) => l.split(' ').next() == Some(first),
        (_, Some(first)) => l.split(' ').next() == Some(first) && l.contains(' '),
        _ => plain_words(x).join(" ") == l,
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

/// The press takes something away, rather than sending or buying it.
fn takes_away(label: &str) -> bool {
    const FIRST: &[&str] = &["cancel", "withdraw", "unsubscribe", "delete", "remove", "erase", "empty", "clear", "uninstall", "discard", "format", "move"];
    plain_words(label).first().is_some_and(|w| FIRST.contains(&w.as_str()))
}

/// Words for a box that the task never gave and the window doesn't show: an address, a long
/// number, a name out of thin air ("Kim"), a remark in place of the words ("(not given)").
/// A box for writing takes what the model writes, but no invented address or number.
///
/// The words that came from nowhere.
pub fn made_up(text: &str, task: &str, view: &View, writing: bool) -> Option<String> {
    if text.starts_with('(') && text.ends_with(')') && !task.contains(text) {
        return Some(text.into());
    }
    if let (Some(a), Some(b)) = (text.find('['), text.rfind(']'))
        && a < b
        && !task.contains('[')
    {
        return Some(text[a..=b].into());
    }
    let given = plain_words(&format!("{task} {}", view.text()));
    // "0" for "empty the amount", "4" out of nowhere: a number needs one in the task, in figures or words.
    const COUNTS: &[&str] = &[
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "twenty", "thirty", "fifty",
        "hundred", "half", "quarter", "noon", "midnight", "fifteen", "forty", "sixty", "dozen", "couple", "pair", "both", "twice", "double", "zero", "another", "more", "less",
    ];
    let spelled = plain_words(task).iter().any(|w| COUNTS.contains(&w.as_str()));
    let figures = |s: &str| -> Vec<String> {
        s.split(|c: char| !c.is_ascii_digit()).filter(|n| !n.is_empty()).map(str::to_string).collect()
    };
    let seen = figures(&format!("{task} {}", view.text()));
    let alone = !text.trim().is_empty() && text.trim().chars().all(|c| c.is_ascii_digit() || ".,".contains(c));
    if !spelled && let Some(n) = figures(text).into_iter().find(|n| (alone || n.len() > 1) && !seen.contains(n)) {
        return Some(n);
    }
    let words: Vec<String> = plain_words(text).into_iter().filter(|w| w.len() > 2 && w.chars().all(char::is_alphabetic)).collect();
    let stem = |w: &str| w.chars().take(4).collect::<String>();
    if !writing && !words.is_empty() && !words.iter().any(|w| given.iter().any(|g| stem(g) == stem(w))) {
        return Some(text.into());
    }
    let squash = |s: &str| s.chars().filter(|c| c.is_alphanumeric() || *c == '@').collect::<String>().to_lowercase();
    let known = squash(task) + &squash(&view.text());
    let unknown = |w: &&str| {
        let digits = w.chars().filter(char::is_ascii_digit).count();
        ((w.contains('@') && w.contains('.')) || digits >= 5) && !known.contains(&squash(w))
    };
    text.split_whitespace().find(unknown).map(str::to_string)
}

/// A note that what it looks for is not here.
fn says_nothing(note: &str) -> Option<String> {
    let l = format!(" {} ", note.to_lowercase().replace('\u{2019}', "'"));
    [" not shown", " not here", " not given", " not visible", " can't ", " cannot ", " unknown", " assume"].iter().any(|x| l.contains(x)).then(|| note.to_string())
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
    /// How many times longer than usual this window may take to show what was done to it.
    fn patience(&self) -> u64 {
        1
    }
    /// Work in this window only: no other is shown or gone to until this is taken back.
    fn alone(&mut self, _yes: bool) {}
    /// This window can't do the task: have the next look tell of every other window that could
    /// have a part in it. Whether there are any it did not tell of before.
    fn look_wider(&mut self, _task: &str) -> bool {
        false
    }
    /// Called between two looks while waiting for the window to change.
    fn pause(&mut self) {
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The model: messages in (role, text), its answer out.
pub trait Brain {
    fn answer(&mut self, messages: &[(&str, &str)]) -> Result<String, String>;
    /// Whether [`Self::says_yes`] is worth asking.
    fn can_say(&self) -> bool {
        false
    }
    /// A task split between windows, in the lines `grammar` allows. `None`: it can't.
    fn split(&mut self, _messages: &[(&str, &str)], _grammar: &str) -> Option<String> {
        None
    }
    /// Yes or no to the last message. `None`: it can't say.
    fn says_yes(&mut self, _messages: &[(&str, &str)]) -> Option<bool> {
        None
    }
    /// Whether this brain was fine-tuned on the DSL and should use the compact system prompt.
    fn short_prompt(&self) -> bool {
        false
    }
    /// Optional Tier-2 escalation brain invoked only when the primary model loops, hallucinates,
    /// hits a safety block, or gives up.
    fn escalate(&mut self, _messages: &[(&str, &str)]) -> Option<Result<String, String>> {
        None
    }
    /// Optional Tier-2 escalation for multi-window task splitting when the local split looks
    /// malformed or drops a cross-window dependency.
    fn escalate_split(&mut self, _messages: &[(&str, &str)], _grammar: &str) -> Option<String> {
        None
    }
    /// Optional Tier-2 fallback for binary `yes`/`no` checks when the primary check fails.
    fn escalate_says_yes(&mut self, _messages: &[(&str, &str)]) -> Option<bool> {
        None
    }
    /// Reset per-part escalation state when advancing to a fresh window part.
    fn reset_part(&mut self) {}
    /// Optional trajectory hook called after each model turn (`plan` / `split` / `escalate`) for RL logging.
    fn on_turn(&mut self, _kind: &str, _prompt: &str, _answer: &str, _latency_ms: u128) {}
    /// Self-distillation flywheel hook: records a `(local_attempt, subsidy_answer)` pair whenever
    /// Tier-2 intelligence subsidy rescues a turn.
    fn on_subsidy(
        &mut self,
        _kind: &str,
        _prompt: &str,
        _local_attempt: &str,
        _subsidy_answer: &str,
        _latency_ms: u128,
    ) {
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
    brain.says_yes(&messages).or_else(|| brain.escalate_says_yes(&messages)) == Some(true)
}

/// A control that was seen on a page before this one: its name there, and where. Of several that
/// could be meant, the one that shares most words with the task.
fn seen_at<'s>(name: &str, task: &str, seen: &'s [(String, String)], view: &View) -> Option<(&'s str, &'s str)> {
    let (q, asked) = (plain_words(name), plain_words(task));
    let here = view.place();
    seen.iter()
        .filter(|(n, at)| *at != here && !q.is_empty() && { let n = plain_words(n); q.iter().all(|w| n.contains(w)) })
        .max_by_key(|(n, _)| plain_words(n).iter().filter(|w| asked.contains(w)).count())
        .map(|(n, at)| (n.as_str(), at.as_str()))
}

/// The words that say something, cut to their beginning ("ticked" and "tick" are one).
fn stems(s: &str) -> Vec<String> {
    const SMALL: &[&str] = &["the", "and", "for", "from", "with", "new", "that", "this", "then", "off", "its", "has", "are", "was"];
    plain_words(s).into_iter().filter(|w| w.len() > 2 && !SMALL.contains(&w.as_str())).map(|w| w.chars().take(4).collect()).collect()
}

/// What the model hears when a step's control is not there: where it was seen, what there is
/// instead, or what could lead to it. `at` is the page it is on, by what was pressed.
fn not_here(step: &Step, task: &str, view: &View, seen: &[(String, String)], visited: &[String], at: &str) -> String {
    let name = &step.name;
    if let Some((there, place)) = seen_at(name, task, seen, view) {
        return format!("(there is no \"{name}\" here. For that, go back to {place} and use \"{there}\")");
    }
    // A box the task itself names ("my signature") is that box, not whichever is here.
    let named = stems(name).iter().any(|w| stems(task).contains(w));
    if let Do::Type(text) = &step.what
        && !named
    {
        let boxes: Vec<&str> =
            view.rows.iter().filter(|r| r.kind == Kind::Text && r.value.as_deref().unwrap_or("").is_empty()).map(|r| r.name.as_str()).take(6).collect();
        if !boxes.is_empty() {
            return format!("(there is no box \"{name}\" here: \"{text}\" goes in one of these, \"{}\", or on another page)", boxes.join("\", \""));
        }
    }
    // "Cancel", where the button is called "Delete event".
    if takes_away(name)
        && let Some(b) = view.rows.iter().find(|r| r.kind == Kind::Button && takes_away(&r.name))
    {
        return format!("(there is no \"{name}\" here. The button for that is \"{}\", if it is about the right thing)", b.name);
    }
    let instead = near(name, task, view);
    if !instead.is_empty() {
        return format!("(there is no \"{name}\" here, but there is {instead})");
    }
    let mut leads = view.rows.iter().filter(|r| r.leads_on());
    if (matches!(step.what, Do::Turn(_) | Do::Set(_)) || (named && matches!(step.what, Do::Type(_))))
        && let Some(r) = leads.clone().find(|r| holds_settings(&r.name) && r.name != at)
    {
        return format!("(there is no \"{name}\" here. Such things are behind \"{}\": press it)", r.name);
    }
    let pages: Vec<&str> = leads.by_ref().filter(|r| !visited.contains(&r.name)).map(|r| r.name.as_str()).take(7).collect();
    if pages.is_empty() {
        return format!("(there is no \"{name}\" here)");
    }
    format!("(there is no \"{name}\" here. What there is to look behind: {})", pages.join(", "))
}

/// Names in the window that share a word with one that is not there, or with the task.
fn near(name: &str, task: &str, view: &View) -> String {
    let (n, asked) = (stems(name), stems(task));
    let mut hits: Vec<(usize, &Row)> = view
        .rows
        .iter()
        .map(|r| {
            let own = stems(&r.name);
            let count = |list: &[String]| list.iter().filter(|w| own.contains(w)).count();
            (count(&n) * 2 + count(&asked), r)
        })
        .filter(|(fit, _)| *fit > 0)
        .collect();
    hits.sort_by_key(|(fit, _)| std::cmp::Reverse(*fit));
    hits.iter().take(3).map(|(_, r)| r.line()).collect::<Vec<_>>().join(", ")
}

/// A button that does one thing to a thing listed beside it: "Star Trip to Oslo".
fn acts_on_another(button: &Row, view: &View) -> bool {
    let b = stems(&button.name);
    button.kind == Kind::Button
        && b.len() > 2
        && view.rows.iter().any(|r| {
            let own = stems(&r.name);
            matches!(r.kind, Kind::Link | Kind::ListItem) && b[1..].iter().all(|w| own.contains(w))
        })
}

/// The one link clearly named by the task: first an exact multi-word match ("Water bottle" for
/// "two water bottles, the steel ones"), else a unique catalog/priced link (`value.is_some()`)
/// sharing a distinctive noun stem ("Wireless mouse": $24 for "put a white mouse in my cart").
fn named_in_task(task: &str, view: &View, visited: &[String]) -> Option<String> {
    let asked = stems(task);
    let mut exact = view.rows.iter().filter(|r| {
        let own = stems(&r.name);
        r.kind == Kind::Link && own.len() > 1 && own.iter().all(|w| asked.contains(w)) && !visited.contains(&r.name)
    });
    if let Some(hit) = exact.next().filter(|_| exact.next().is_none()) {
        return Some(hit.name.clone());
    }
    const GENERIC: &[&str] = &[
        "shop", "cart", "orde", "acco", "help", "home", "back", "mail", "task", "sett", "next",
        "prev", "more", "view", "edit", "file", "save", "open", "page", "list", "item", "menu",
        "link", "prod", "cont", "canc", "dele", "send", "sear", "find",
    ];
    let distinctive: Vec<&String> = asked
        .iter()
        .filter(|w| w.len() >= 4 && !GENERIC.contains(&w.as_str()))
        .collect();
    if distinctive.is_empty() {
        return None;
    }
    let mut unique = view.rows.iter().filter(|r| {
        r.kind == Kind::Link
            && r.value.is_some()
            && !visited.contains(&r.name)
            && stems(&r.name).iter().any(|w| distinctive.contains(&w))
    });
    unique.next().filter(|_| unique.next().is_none()).map(|r| r.name.clone())
}

/// `then` presses a button that is here already and is about the very thing `step` would open
/// ("Star Trip to Oslo" beside the link "Kim: Trip to Oslo"): opening it first loses the button.
fn has_its_own_button(task: &str, step: &Step, then: Option<&Step>, view: &View) -> bool {
    let Some(then) = then.filter(|t| matches!(t.what, Do::Press | Do::Turn(_)) && matches!(step.what, Do::Press | Do::Open)) else { return false };
    let Some(link) = view.rows.iter().find(|r| r.name == step.name && matches!(r.kind, Kind::Link | Kind::ListItem)) else { return false };
    let Some(button) = view.rows.iter().find(|r| r.name == then.name && (r.kind == Kind::Button || r.is_switch())) else { return false };
    let own = stems(&link.name);
    let shared = stems(&button.name).iter().filter(|w| own.contains(w)).count();
    shared >= 2 && shared + 1 >= stems(&button.name).len() && stems(task).contains(&stems(&button.name)[0])
}

/// A step the task speaks of ("star the mail") whose control was not there, and which nothing
/// done since makes up for. Each is told of once.
fn left_undone(task: &str, done: &[String], missed: &mut Vec<String>) -> Option<String> {
    let same = |s: &str| stems(&plain_words(s).iter().map(|w| same_word(w)).collect::<Vec<_>>().join(" "));
    let asked = same(task);
    let did: Vec<Vec<String>> = done.iter().filter(|d| !d.starts_with('(')).map(|d| same(d)).collect();
    let left = std::mem::take(missed).into_iter().find(|m| {
        let own = same(m);
        own.iter().any(|w| asked.contains(w)) && !did.iter().any(|d| own.iter().all(|w| d.contains(w)))
    })?;
    Some(format!("(\"{left}\" was never done. If the task needs it, go back to where it can be done; if not, say done)"))
}

const PART_OF: &[(&str, &str)] = &[
    ("system", "You are told a task and one change that could be made. Say yes when the task asks for that change, in these or other words, no when it is about something else."),
    ("user", "Task: mute the computer and make the text bigger\nChange: turn off \"Sound\""),
    ("assistant", "yes"),
    ("user", "Task: mute the computer and make the text bigger\nChange: turn off \"Clock\""),
    ("assistant", "no"),
    ("user", "Task: stop asking me for my password\nChange: turn on \"Remember me\""),
    ("assistant", "yes"),
    ("user", "Task: book for two with breakfast\nChange: turn on \"Send me news\""),
    ("assistant", "no"),
    ("user", "Task: get rid of the letter from Ann\nChange: press \"Pin Letter from Ann\""),
    ("assistant", "no"),
    ("user", "Task: keep the letter from Ann at the top\nChange: press \"Pin Letter from Ann\""),
    ("assistant", "yes"),
];

fn part_of(brain: &mut dyn Brain, task: &str, step: &Step) -> bool {
    let how = match step.what {
        Do::Turn(true) => "turn on",
        Do::Turn(false) => "turn off",
        _ => "press",
    };
    let q = format!("Task: {task}\nChange: {how} \"{}\"", step.name);
    let mut messages = PART_OF.to_vec();
    messages.push(("user", &q));
    brain.says_yes(&messages).or_else(|| brain.escalate_says_yes(&messages)) != Some(false)
}

/// Asked before anything is taken away: a task can speak of deleting one thing and moving another.
const TAKEN: &[(&str, &str)] = &[
    ("system", "You are told a task, what is open, and a button that takes something away for good. Say yes only when the task wants that very thing gone; no when the task wants it kept, moved or changed."),
    ("user", "Task: move the trip to Sunday and cancel the hotel\nOpen: Trip, Monday\nButton: Delete event"),
    ("assistant", "no"),
    ("user", "Task: move the trip to Sunday and cancel the hotel\nOpen: Bookings\nButton: Cancel booking 71, Hotel Bristol"),
    ("assistant", "yes"),
    ("user", "Task: get rid of the note about milk\nOpen: Milk\nButton: Delete"),
    ("assistant", "yes"),
    ("user", "Task: rename the photo and delete the old plan\nOpen: Photo.png\nButton: Delete"),
    ("assistant", "no"),
    ("user", "Task: throw out what is finished\nOpen: To do\nButton: Clear finished"),
    ("assistant", "yes"),
    ("user", "Task: write the report again from the start\nOpen: Report\nButton: Clear all"),
    ("assistant", "yes"),
];

/// "cancel the webcam order": the words after the wish name what the button names, or what is open.
fn named_to_go(task: &str, label: &str, open: &str) -> bool {
    const WISH: &[&str] = &["cancel", "delete", "remove", "erase", "clear", "drop", "discard", "rid", "trash", "throw", "toss", "uninstall", "undo"];
    let (words, label) = (plain_words(task), plain_words(label));
    let open = plain_words(open);
    let thing: Vec<&String> = label.iter().skip(1).chain(&open).filter(|w| w.len() > 3 || w.chars().all(|c| c.is_ascii_digit())).collect();
    words.iter().enumerate().filter(|(_, w)| WISH.contains(&w.as_str())).any(|(i, _)| {
        // up to the next part of the task
        let after: Vec<&String> = words[i + 1..].iter().take(6).take_while(|w| !["and", "then", "but"].contains(&w.as_str())).collect();
        if after.iter().any(|w| ["all", "every", "each", "both", "everything", "them", "two", "three", "four", "five"].contains(&w.as_str())) {
            return same_word(&label[0]) == same_word(&words[i]);
        }
        let named = |w: &&&String| !["order", "event", "item", "task", "mail", "file"].contains(&w.as_str());
        thing.iter().filter(named).any(|t| after.contains(t))
    })
}

fn wants_gone(brain: &mut dyn Brain, task: &str, open: &str, label: &str) -> bool {
    let q = format!("Task: {task}\nOpen: {open}\nButton: {label}");
    let mut messages = TAKEN.to_vec();
    messages.push(("user", &q));
    brain.says_yes(&messages).or_else(|| brain.escalate_says_yes(&messages)) != Some(false)
}

/// "tick it off my list", "check off the milk", "mark it as done".
fn ticks_off(task: &str) -> bool {
    let w = plain_words(task);
    let has = |list: &[&str]| w.iter().any(|x| list.contains(&x.as_str()));
    has(&["tick", "check", "cross", "mark"]) && has(&["off", "done", "finished", "complete", "completed"])
}

/// "two notebooks", about to be put in the cart as one: a number of the task that no step has,
/// with a box for it here. Told once, before the button is pressed.
fn left_uncounted(task: &str, done: &[String], view: &View, told: &mut bool) -> Option<String> {
    const FOR: &[&str] = &["quantity", "qty", "amount", "number", "count", "copies", "nights", "guests", "people"];
    let place = view.rows.iter().find(|r| r.kind == Kind::Text && plain_words(&r.name).iter().any(|w| FOR.contains(&w.as_str())))?;
    const COUNTS: &[(&str, &str)] =
        &[("two", "2"), ("three", "3"), ("four", "4"), ("five", "5"), ("six", "6"), ("seven", "7"), ("eight", "8"), ("nine", "9"), ("ten", "10"), ("dozen", "12")];
    let did = plain_words(&done.iter().filter(|d| !d.starts_with('(')).cloned().collect::<Vec<_>>().join(" "));
    // The number is said of the thing on this page, or of the box: "two notebooks", "3 copies".
    // Not "9 Hill Lane".
    let about = stems(&format!("{} {} {} {}", view.title, view.page, done.iter().rev().find(|d| d.starts_with("pressed") || d.starts_with("opened")).map_or("", |d| d.as_str()), place.name));
    let asked = plain_words(task);
    let of_it = |i: usize| asked[i + 1..].iter().take(2).flat_map(|w| stems(w)).any(|w| about.contains(&w));
    let (word, n) = COUNTS
        .iter()
        .find(|(w, n)| (0..asked.len()).any(|i| (asked[i] == *w || asked[i] == *n) && of_it(i)) && !did.iter().any(|d| d == w || d == n))?;
    if std::mem::replace(told, true) {
        return None;
    }
    Some(format!("(the task says {word}: put {n} in \"{}\" first, if that is what it is for)", place.name))
}

/// The button that ends a form.
fn commits(label: &str) -> bool {
    plain_words(label).first().is_some_and(|w| ["save", "send", "add", "ok", "create", "submit", "apply", "done"].contains(&w.as_str()))
}

/// The boxes with nothing in them, but for those named: there at the start, or typed in since.
fn empty_boxes<'v>(view: &'v View, first: &[String]) -> Vec<&'v str> {
    let empty = |r: &&Row| r.kind == Kind::Text && r.value.as_deref().is_some_and(|v| v.trim().is_empty());
    view.rows.iter().filter(empty).map(|r| r.name.as_str()).filter(|n| !is_search(n) && !first.iter().any(|f| f == n)).take(5).collect()
}

/// The same for words of the task that found no box: "Lunch with Mia" for a box that turned out
/// to be called "Title".
fn left_unwritten(task: &str, done: &[String], unwritten: &mut [(String, u8)]) -> Option<String> {
    let asked = stems(task);
    let did: Vec<String> = done.iter().filter(|d| !d.starts_with('(')).flat_map(|d| stems(d)).collect();
    // told of twice at most
    let (left, told) = unwritten.iter_mut().find(|(t, told)| {
        let own = stems(t);
        *told < 2 && !own.is_empty() && own.iter().all(|w| asked.contains(w)) && !own.iter().all(|w| did.contains(w))
    })?;
    *told += 1;
    Some(format!("(\"{left}\" was never put anywhere. If the task needs it, find its box; if not, say done)"))
}

/// The words of the last two pages before this one, for the model: a seat, a price, an address
/// that is wanted on the next.
fn read_before(read: &[(String, String)]) -> String {
    read.iter().rev().take(2).map(|(at, said)| format!("\nRead before, on {at}: {}", clip(said, 160))).collect()
}

/// What was kept from other windows.
fn noted(done: &[String]) -> String {
    done.iter().filter_map(|d| d.strip_prefix("noted: ")).collect::<Vec<_>>().join(" ")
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
    pub executed: Vec<Step>,
    pub end: End,
    pub turns: usize,
}

impl Step {
    pub fn to_compiled(&self) -> Option<crate::playbook::CompiledStep> {
        let (op, val) = match &self.what {
            Do::Press => ("press", ""),
            Do::Open => ("open", ""),
            Do::Turn(true) => ("turn_on", ""),
            Do::Turn(false) => ("turn_off", ""),
            Do::Set(v) => ("set", v.as_str()),
            Do::Type(t) => ("type", t.as_str()),
            Do::Clear => ("clear", ""),
            Do::Enter => ("enter", ""),
            Do::GoTo => ("go_to", ""),
            Do::Note => return None,
        };
        Some(crate::playbook::CompiledStep {
            op: op.into(),
            name: self.name.clone(),
            value: val.into(),
        })
    }

    pub fn from_compiled(c: &crate::playbook::CompiledStep) -> Option<Self> {
        let what = match c.op.as_str() {
            "press" => Do::Press,
            "open" => Do::Open,
            "turn_on" => Do::Turn(true),
            "turn_off" => Do::Turn(false),
            "set" => Do::Set(c.value.clone()),
            "type" => Do::Type(c.value.clone()),
            "clear" => Do::Clear,
            "enter" => Do::Enter,
            "go_to" => Do::GoTo,
            _ => return None,
        };
        Some(Self { what, name: c.name.clone() })
    }
}

/// Address bar text boxes in browsers update BEFORE the new page DOM swaps in UIA.
fn is_url_bar(r: &Row) -> bool {
    r.kind == Kind::Text
        && r.value
            .as_deref()
            .is_some_and(|v| v.starts_with("http://") || v.starts_with("https://") || v.starts_with("file://"))
}

/// True when the window has genuinely moved on after a click. When `opened` is true (a link/tab
/// navigation), ignores URL-bar-only changes so we never send a half-navigated stale page to the
/// model before the new page's controls appear.
fn page_changed(before: &View, now: &View, opened: bool) -> bool {
    if !opened {
        return now != before;
    }
    if now.page != before.page || now.title != before.title || now.texts != before.texts {
        return true;
    }
    let a = now.rows.iter().filter(|r| !is_url_bar(r));
    let b = before.rows.iter().filter(|r| !is_url_bar(r));
    !a.eq(b)
}

/// What a replay says when it had begun and could not go on.
pub const LEFT_OFF: &str = "Couldn't finish: the window has no";

/// Replay a compiled, non-destructive UIA playbook directly against `desk` with zero LLM calls.
/// Returns `Ok(done_lines)` if every step matched and succeeded cleanly, or `Err(why)` on user
/// takeover/refusal, or `Ok(vec)` empty / partial if the UI changed (caller falls back to planner).
pub fn replay_compiled(
    task: &str,
    compiled: &[crate::playbook::CompiledStep],
    desk: &mut dyn Desk,
    on_step: &mut dyn FnMut(&str),
) -> Result<Option<Vec<String>>, String> {
    let steps: Vec<Step> = compiled.iter().filter_map(Step::from_compiled).collect();
    if steps.len() != compiled.len() || steps.is_empty() {
        return Ok(None);
    }
    let Some(mut view) = look_until(desk, task, 1_000, &|v| !v.rows.is_empty()) else {
        return Ok(None);
    };
    let mut done: Vec<String> = Vec::new();
    // A button was pressed (a box filled in or a page opened can be so again). From there on the
    // task can't be handed on to be worked out from the start: "Add" would be pressed twice.
    let mut acted = false;
    let gave_up = |acted: bool, done: &[String], next: &Step| {
        if acted { Err(format!("{}. {LEFT_OFF} \"{}\"", done.join(". "), next.name)) } else { Ok(None) }
    };
    for (idx, step) in steps.iter().enumerate() {
        desk.heard()?;
        if step.what == Do::GoTo {
            match desk.go_to(&step.name) {
                Ok(line) => {
                    on_step(&line);
                    done.push(line);
                    let before = view.clone();
                    let wait = 900 * desk.patience();
                    if let Some(v) = look_until(desk, task, wait, &|v| page_changed(&before, v, true)) {
                        view = v;
                    }
                    continue;
                }
                Err(Miss::Stop(why)) => return Err(why),
                Err(Miss::NoEffect(_)) => return gave_up(acted, &done, step),
            }
        }
        let Some((resolved, row)) = aim(step, &view).map(|(s, r)| (s, r.clone())) else {
            // UI layout changed or step not present yet: abort replay cleanly (no wrong clicks)
            // ONLY if nothing has been mutated yet.
            return gave_up(acted, &done, step);
        };
        if matches!(resolved.what, Do::Press | Do::Open) && not_asked_for(&row.name, task) {
            return gave_up(acted, &done, step);
        }
        if let Do::Turn(on) = resolved.what
            && row.on == Some(on)
        {
            done.push(format!("\"{}\" is {} already", row.name, if on { "on" } else { "off" }));
            continue;
        }
        match desk.act(&resolved, &row) {
            Ok(line) => {
                on_step(&line);
                done.push(line);
                let opened = matches!(row.kind, Kind::Link | Kind::ListItem | Kind::TreeItem | Kind::Tab);
                acted |= !opened && matches!(resolved.what, Do::Press | Do::Open | Do::Enter);
                if idx + 1 < steps.len() && (opened || !matches!(resolved.what, Do::Type(_) | Do::Clear)) {
                    let before = view.clone();
                    let next_step = &steps[idx + 1];
                    let wait = 900 * desk.patience();
                    let Some(v) = look_until(desk, task, wait, &|v| {
                        page_changed(&before, v, opened) && (next_step.what == Do::GoTo || aim(next_step, v).is_some())
                    }) else {
                        return gave_up(acted, &done, next_step);
                    };
                    view = v;
                }
            }
            Err(Miss::Stop(why)) => return Err(why),
            Err(Miss::NoEffect(_)) => return gave_up(acted, &done, step),
        }
    }
    Ok(Some(done))
}

/// Wait up to `ms` for a look that `ready` likes; the last look either way.
fn look_until(desk: &mut dyn Desk, task: &str, ms: u64, ready: &dyn Fn(&View) -> bool) -> Option<View> {
    let end = Instant::now() + Duration::from_millis(if cfg!(test) { ms / 40 } else { ms });
    loop {
        let view = desk.look(task);
        if view.as_ref().is_some_and(ready) || Instant::now() >= end {
            return view;
        }
        desk.pause();
    }
}

/// Told once in a window, and once more when something was done since.
fn may_push(pushed: &[(String, usize)], title: &str, acted: usize) -> bool {
    let mut here = pushed.iter().filter(|(t, _)| t == title);
    match (here.next(), here.next()) {
        (None, _) => true,
        (Some((_, then)), None) => acted > *then,
        _ => false,
    }
}

/// Said once to a model that gives up or goes in circles: where it has not looked.
fn look_further(task: &str, view: &View, visited: &[String], gone_to: &[String]) -> String {
    let left: Vec<&str> =
        view.rows.iter().filter(|r| r.leads_on() && !visited.contains(&r.name)).map(|r| r.name.as_str()).take(8).collect();
    let elsewhere: Vec<String> = view.others.iter().filter(|(w, _)| !gone_to.contains(w)).map(|(w, has)| {
        let pages = has.split_once('(').and_then(|(_, t)| t.split_once(')')).map_or("", |(p, _)| p);
        if pages.is_empty() { format!("\"{w}\"") } else { format!("\"{w}\": behind {pages}") }
    }).collect();
    let sight = near("", task, view);
    let mut out = match sight.is_empty() {
        true => "(it is not on this page".to_string(),
        false => format!("(it may be here by another name: {sight}. Open it: a color, a size or a number is set on its own page"),
    };
    if !left.is_empty() {
        out.push_str(&format!(". Not looked at yet: {}", left.join(", ")));
    }
    if !elsewhere.is_empty() {
        out.push_str(&format!(". It may be in the other window, {}", elsewhere.join("; ")));
    }
    out + ". Open the one that could lead to it; if none could, say cant)"
}

fn is_search(name: &str) -> bool {
    plain_words(name).iter().any(|w| ["search", "find", "filter"].contains(&w.as_str()))
}

/// The page changed and nothing on it has the words that were searched for.
fn found_nothing(before: &View, now: &View, words: &str) -> bool {
    let q = plain_words(words);
    let rows = |v: &View| -> Vec<String> { v.rows.iter().filter(|r| r.kind != Kind::Text).map(|r| r.name.clone()).collect() };
    rows(now) != rows(before)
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

fn holds_settings(name: &str) -> bool {
    plain_words(name).iter().any(|w| ["account", "profile", "settings", "preferences", "options"].contains(&w.as_str()))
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
            // "set Theme to Dark" where the switch is "Dark theme"
            if let Some(r) = view.find(&format!("{} {v}", step.name), Row::is_switch) {
                return same(Do::Turn(true), r);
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
        Do::Note => None,
        Do::Press | Do::Open | Do::GoTo => {
            let what = if step.what == Do::Open { Do::Open } else { Do::Press };
            // Where there are no settings by that name, a page keeps them with the account.
            let settings = || {
                let asked = same_word(plain_words(&step.name).first()?) == "settings";
                view.rows.iter().find(|r| asked && r.leads_on() && holds_settings(&r.name))
            };
            let r = view.find(&step.name, any).or_else(|| view.find(&step.name, |_| true)).or_else(settings)?;
            match r.on {
                Some(on) if r.is_switch() => same(Do::Turn(!on), r),
                _ => same(what, r),
            }
        }
    }
}

/// Work `task` out on `desk`. `on_step` hears of each step as it is done.
pub fn run(task: &str, desk: &mut dyn Desk, brain: &mut dyn Brain, on_step: &mut dyn FnMut(&str)) -> Outcome {
    let (initial, parts) = parts_of_with_view(task, desk, brain);
    let Some(parts) = parts else { return run_part(task, desk, brain, on_step, initial) };
    note!("[plan] parts: {}", parts.iter().map(|(w, t)| format!("{w}: {t}")).collect::<Vec<_>>().join(" / "));
    let mut all = Outcome { done: Vec::new(), executed: Vec::new(), end: End::Done, turns: 1 };
    let mut at = initial.as_ref().map(|v| v.title.clone()).unwrap_or_else(|| desk.look(task).map(|v| v.title).unwrap_or_default());
    let mut cached_view = initial;
    let several = parts.len() > 1;
    for (window, part) in parts {
        brain.reset_part();
        desk.alone(false);
        let start_view = if window != at {
            cached_view = None;
            match desk.go_to(&window) {
                Ok(line) => {
                    on_step(&line);
                    all.done.push(line);
                    all.executed.push(Step { what: Do::GoTo, name: window.clone() });
                }
                Err(Miss::Stop(why)) => return Outcome { end: End::Stopped(why), ..all },
                Err(Miss::NoEffect(why)) => {
                    all.end = End::Cant(why);
                    continue;
                }
            }
            None
        } else {
            cached_view.take().filter(|_| !several)
        };
        // What was found goes in the words of the next part: there it is not overlooked.
        let known: Vec<&str> = all.done.iter().filter_map(|d| d.strip_prefix("noted: ")).collect();
        let part = if known.is_empty() { part } else { format!("{part} (known: {})", known.join("; ")) };
        desk.alone(several);
        let out = run_part(&part, desk, brain, on_step, start_view);
        all.turns += out.turns;
        all.done.extend(out.done);
        all.executed.extend(out.executed);
        match out.end {
            End::Done => {}
            End::Stopped(why) => return Outcome { end: End::Stopped(why), ..all },
            // The rest is still worth doing; what was only looked up may be seen from there too.
            End::Cant(need) if !part.starts_with("find ") && all.end == End::Done => all.end = End::Cant(need),
            End::Cant(_) => {}
        }
        at = desk.look(task).map(|v| v.title).unwrap_or_default();
    }
    desk.alone(false);
    all
}

/// The instructions and examples for splitting a task between windows.
const SPLIT: &str = include_str!("split.txt");

fn parse_split_parts(said: &str, allowed_titles: &[String]) -> Vec<(String, String)> {
    let mut parts: Vec<(String, String)> = Vec::new();
    for line in said.lines() {
        let Some((window, part)) = line.strip_prefix("in \"").and_then(|l| l.split_once("\": ")) else { continue };
        let part = part.trim();
        if !allowed_titles.is_empty() && !allowed_titles.iter().any(|t| t == window) {
            continue;
        }
        // "keep my orders" is no work
        let first = plain_words(part);
        if part.is_empty() || first.first().is_some_and(|w| ["keep", "leave", "don't", "dont", "not", "nothing"].contains(&w.as_str())) || parts.len() == 8 {
            continue;
        }
        // Two parts for one address are one message, sent when all of it is known.
        let to = |t: &str| t.split_whitespace().find(|w| w.contains('@')).map(str::to_string);
        let mut part = part.to_string();
        if let Some(i) = parts.iter().position(|(w, t)| w == window && to(t).is_some() && to(t) == to(&part))
            && parts[i + 1..].iter().all(|(_, t)| t.starts_with("find "))
        {
            part = format!("{}, and in the same message {part}", parts.remove(i).1);
        }
        parts.push((window.to_string(), part));
    }
    parts
}

/// Detect when a small local model's multi-window split likely missed a cross-window dependency
/// (e.g. put a 2-window task into only 1 window, or forgot a `find ...` lookup step).
fn split_looks_suspect(task: &str, windows: &[(String, String)], parts: &[(String, String)]) -> bool {
    if parts.is_empty() {
        return true;
    }
    if windows.len() < 2 {
        return false;
    }
    let unique_wins: std::collections::HashSet<&str> = parts.iter().map(|(w, _)| w.as_str()).collect();
    if unique_wins.len() >= 2 {
        return false;
    }
    // Check if the task mentions facts/actions belonging to two different windows.
    let task_stems = stems(task);
    let low = task.to_ascii_lowercase();
    let matched_windows = windows
        .iter()
        .filter(|(t, has)| {
            let ws = stems(&format!("{t} {has}"));
            ws.iter().any(|w| task_stems.contains(w))
        })
        .count();
    let has_transfer = ["total", "price", "cost", "costs", "seat", "coach", "order number", "due"]
        .iter()
        .any(|k| low.contains(k))
        && ["mail", "email", "tell", "send", "ask", "task", "note", "signature", "write"]
            .iter()
            .any(|k| low.contains(k));
    matched_windows >= 2 || has_transfer
}

/// The parts of a task that could need more than one window: which window, and what to do there.
/// A small model does one part in one window well and loses its way between two. `None`: there is
/// one window, or the model said nothing of use.
#[cfg_attr(not(test), allow(dead_code))]
fn parts_of(task: &str, desk: &mut dyn Desk, brain: &mut dyn Brain) -> Option<Vec<(String, String)>> {
    parts_of_with_view(task, desk, brain).1
}

fn parts_of_with_view(task: &str, desk: &mut dyn Desk, brain: &mut dyn Brain) -> (Option<View>, Option<Vec<(String, String)>>) {
    let Some(view) = desk.look(task) else {
        return (None, None);
    };
    if view.others.is_empty() {
        return (Some(view), None);
    }
    let gist = |rows: &[Row]| rows.iter().filter(|r| r.leads_on() || r.kind == Kind::Text).map(|r| r.name.as_str()).take(7).collect::<Vec<_>>().join(", ");
    let mut windows = vec![(view.title.clone(), gist(&view.rows))];
    for (title, has) in &view.others {
        let names = has.split_once('(').and_then(|(_, t)| t.split_once(')')).map_or("", |(n, _)| n);
        if !windows.iter().any(|(t, _)| t == title) {
            windows.push((title.clone(), names.to_string()));
        }
    }
    let list: Vec<String> = windows.iter().map(|(t, has)| format!("\"{t}\": {has}")).collect();
    let q = format!("Windows:\n{}\n\nTask: {task}", list.join("\n"));
    let mut messages = examples(SPLIT);
    messages.push(("user", &q));
    let title = |t: &str| t.replace('\\', "\\\\").replace('"', "\\\"");
    let allowed_titles: Vec<String> = windows.iter().map(|(t, _)| t.clone()).collect();
    let titles: Vec<String> = windows.iter().map(|(t, _)| format!("\"{}\"", title(t))).collect();
    let grammar = format!("root ::= part (\"\\n\" part)*\npart ::= \"in \\\"\" ({}) \"\\\": \" [^\\n]+", titles.join(" | "));
    let t_split = Instant::now();
    let Some(said) = brain.split(&messages, &grammar) else {
        return (Some(view), None);
    };
    brain.on_turn("split", &q, &said, t_split.elapsed().as_millis());
    let mut parts = parse_split_parts(&said, &allowed_titles);
    if split_looks_suspect(task, &windows, &parts) {
        let te = Instant::now();
        if let Some(better) = brain.escalate_split(&messages, &grammar) {
            let ems = te.elapsed().as_millis();
            let better_parts = parse_split_parts(&better, &allowed_titles);
            if !better_parts.is_empty() {
                note!("[plan] split subsidized ({ems} ms): {}", better.replace('\n', " / "));
                brain.on_subsidy("subsidy_split", &q, &said, &better, ems);
                parts = better_parts;
            }
        }
    }
    let out = match parts.as_slice() {
        [] => None,
        // One part is the task itself, whatever words were lost on the way.
        [(window, _)] => Some(vec![(window.clone(), task.to_string())]),
        _ => Some(parts),
    };
    (Some(view), out)
}

/// One part of a task, or all of it.
fn run_part(task: &str, desk: &mut dyn Desk, brain: &mut dyn Brain, on_step: &mut dyn FnMut(&str), initial: Option<View>) -> Outcome {
    let mut task = task.to_string();
    let mut done: Vec<String> = Vec::new();
    let mut executed: Vec<Step> = Vec::new();
    let mut acted = 0usize;
    let mut asked: Vec<(String, Vec<Step>)> = Vec::new();
    let head = preamble_for(brain.short_prompt());
    let mut turns = 0;
    let mut subsidized_turns = 0u8;
    let mut no_progress_streak = 0u8;
    const MAX_SUBSIDY_TURNS: u8 = 4;
    // Told in each window, and with how many steps done, to look behind a page or menu before giving up.
    let mut pushed_on: Vec<(String, usize)> = Vec::new();
    // Windows gone to.
    let mut gone_to: Vec<String> = Vec::new();
    // The page last gone to, by what was pressed, and how it looked.
    let mut here: Option<(String, View)> = None;
    let mut visited: Vec<String> = Vec::new();
    // Told once that it was not done when it said so.
    let mut doubted = false;
    // Changes made: what, where.
    let mut changed: Vec<(Do, String)> = Vec::new();
    // Every control so far and where it was; the steps whose control was not there.
    let mut seen: Vec<(String, String)> = Vec::new();
    let mut missed: Vec<String> = Vec::new();
    // Words meant for a box that was not there under that name.
    let mut unwritten: Vec<(String, u8)> = Vec::new();
    // What the pages before this one said.
    let mut read: Vec<(String, String)> = Vec::new();
    // Opened once what the task names, though the model saw no way.
    let mut opened_named = false;
    // Told once of a number in the task that nothing done so far has.
    let mut counted = false;
    // The last press only opened a menu.
    let mut menu_open = false;
    macro_rules! end {
        ($end:expr) => {{
            done.retain(|d| !d.starts_with('('));
            return Outcome { done, executed, end: $end, turns };
        }};
    }
    let Some(mut view) = initial.filter(|v| v.rows.len() > 1).or_else(|| look_until(desk, &task, 1_500, &|v| v.rows.len() > 1)) else {
        end!(End::Cant("this window does not say what is in it".into()));
    };
    let first_boxes: Vec<String> = view.rows.iter().filter(|r| r.kind == Kind::Text).map(|r| r.name.clone()).collect();
    let mut told_empty: Vec<String> = Vec::new();
    while turns < MAX_TURNS {
        match desk.heard() {
            Err(why) => end!(End::Stopped(why)),
            Ok(Some(more)) => task = format!("{task}. Also: {more}"),
            Ok(None) => {}
        }
        turns += 1;
        for r in view.rows.iter().filter(|r| r.kind != Kind::Text) {
            let at = (r.name.clone(), view.place());
            if !seen.contains(&at) {
                seen.push(at);
            }
        }
        let place = view.place();
        read.retain(|(at, _)| *at != place);
        let before = read_before(&read);
        if !view.texts.is_empty() {
            read.push((place, view.texts.iter().take(6).cloned().collect::<Vec<_>>().join(" | ")));
        }
        let q = question(&view, &task, &done, &before);
        let mut messages = head.clone();
        messages.push(("user", &q));
        let t = Instant::now();
        let answer = match brain.answer(&messages) {
            Ok(a) => {
                let ms = t.elapsed().as_millis();
                note!("[plan] {} controls, thought {} ms: {}", view.rows.len(), ms, a.replace('\n', " / "));
                brain.on_turn("plan", &q, &a, ms);
                a
            }
            Err(why) => end!(End::Stopped(why)),
        };
        let (mut need, mut steps, mut verdict) = parse(&answer);
        // Smart Tier-2 intelligence subsidy: catch loops, premature cant, pure hallucinated
        // controls, unasked destructive presses, or stalled no-progress streaks BEFORE burning
        // extra local turns.
        let stuck_loop = !steps.is_empty() && asked.contains(&(view.text(), steps.clone()));
        let stuck_cant = steps.is_empty()
            && verdict == Verdict::Cant
            && named_in_task(&task, &view, &visited).is_none();
        // Pure hallucination: local proposed controls and the VERY FIRST actionable step doesn't
        // exist on screen (except a menu child immediately after opening a top menu, or go_to).
        let first_hallucinated = !menu_open
            && steps
                .iter()
                .find(|s| !matches!(s.what, Do::Note | Do::GoTo))
                .is_some_and(|s| aim(s, &view).is_none());
        let pre_unsafe = steps.iter().any(|s| {
            matches!(s.what, Do::Press | Do::Open)
                && aim(s, &view).is_some_and(|(_, r)| not_asked_for(&r.name, &task))
        });
        let lazy_done = steps.is_empty() && verdict == Verdict::Done && acted == 0 && done.is_empty();
        if (stuck_loop || stuck_cant || first_hallucinated || pre_unsafe || lazy_done || no_progress_streak >= 2)
            && subsidized_turns < MAX_SUBSIDY_TURNS
        {
            let te = Instant::now();
            if let Some(Ok(better)) = brain.escalate(&messages) {
                subsidized_turns += 1;
                let ems = te.elapsed().as_millis();
                note!("[plan] subsidized ({ems} ms): {}", better.replace('\n', " / "));
                brain.on_subsidy("subsidy", &q, &answer, &better, ems);
                let parsed = parse(&better);
                need = parsed.0;
                steps = parsed.1;
                verdict = parsed.2;
            }
        }
        // "cant", with the very thing the task names in sight: it is opened to see.
        if steps.is_empty() && verdict == Verdict::Cant && !opened_named && let Some(name) = named_in_task(&task, &view, &visited) {
            opened_named = true;
            steps.push(Step { what: Do::Press, name });
        }
        if steps.is_empty() {
            match verdict {
                // Nothing more to do here, or a step that is still open?
                Verdict::Cant if finished(brain, &task, &done) => {
                    if let Some(line) = left_undone(&task, &done, &mut missed) {
                        done.push(line);
                        continue;
                    }
                    end!(End::Done)
                }
                Verdict::Cant if desk.look_wider(&task) => {
                    match desk.look(&task) {
                        Some(v) => view = v,
                        None => end!(End::Cant("the window went away".into())),
                    }
                    done.push("(another window may do it: see Other windows)".into());
                    continue;
                }
                Verdict::Done if menu_open => {
                    menu_open = false;
                    done.push("(its menu is open now: press what the task needs in it)".into());
                    continue;
                }
                Verdict::Done => {
                    if let Some(line) = left_undone(&task, &done, &mut missed).or_else(|| left_unwritten(&task, &done, &mut unwritten)) {
                        done.push(line);
                        continue;
                    }
                    end!(End::Done)
                }
                _ if may_push(&pushed_on, &view.title, acted) && (view.rows.iter().any(Row::leads_on) || !view.others.is_empty()) => {
                    pushed_on.push((view.title.clone(), acted));
                    done.push(look_further(&task, &view, &visited, &gone_to));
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
            if !may_push(&pushed_on, &view.title, acted) || !(view.rows.iter().any(Row::leads_on) || !view.others.is_empty()) {
                end!(End::Cant(need));
            }
            pushed_on.push((view.title.clone(), acted));
            done.push(look_further(&task, &view, &visited, &gone_to));
            continue;
        }
        asked.push(now);

        let mut stale = false; // something was pressed since `view` was read
        let mut opened = false; // that something leads to another page
        let mut mutated_value = false; // at least one value/toggle or non-navigation button acted
        let mut broke = false;
        let mut went: Option<String> = None;
        let mut searched: Option<(String, String)> = None;
        let acted_before = acted;
        let started = view.clone();
        let mut chosen = None; // a step done together with the one before it
        for (i, step) in steps.iter().enumerate() {
            if chosen == Some(i) {
                continue;
            }
            match desk.heard() {
                Err(why) => end!(End::Stopped(why)),
                Ok(Some(more)) => {
                    task = format!("{task}. Also: {more}");
                    broke = true;
                    break;
                }
                Ok(None) => {}
            }
            if step.what == Do::Note && stale {
                broke = true; // noted before the page was seen
                break;
            }
            if step.what == Do::Note {
                // Kept from what is on the window, never from memory.
                if let Some(what) = made_up(&step.name, &task, &view, true).or_else(|| says_nothing(&step.name)) {
                    done.push(format!("(\"{what}\" is not on this window: go to the one that says it)"));
                    broke = true;
                    break;
                }
                let note_line = format!("noted: {}", step.name);
                if done.contains(&note_line) {
                    done.push("(already noted that: take the next action on the window)".into());
                    broke = true;
                    break;
                }
                done.push(note_line);
                continue;
            }
            if stale {
                // What it wants next may still be on its way (a page opening).
                let old = view.clone();
                let wait = 1_200 * desk.patience().min(2);
                match look_until(desk, &task, wait, &|v| aim(step, v).is_some()) {
                    Some(v) => view = v,
                    None => end!(End::Cant("the window went away".into())),
                }
                stale = false;
                // The step was planned for the page before; on this one there may be a better.
                if opened
                    && ((aim(step, &old).is_some() && fresh_controls(&old, &view)) || (unasked_choice(&old, &view, &steps[i..]) && !takes_away(&step.name)))
                {
                    broke = true;
                    break;
                }
            }
            if has_its_own_button(&task, step, steps.get(i + 1), &view) {
                continue;
            }
            // To the window it is in: a no-op at the start of a plan, and lost when it is all of it.
            if step.what == Do::GoTo
                && plain_words(&step.name) == plain_words(&view.title)
                && !view.rows.iter().any(|r| r.leads_on() && plain_words(&r.name) == plain_words(&step.name))
            {
                if i + 1 < steps.len() {
                    continue;
                }
                let pages: Vec<&str> = view.rows.iter().filter(|r| r.leads_on()).map(|r| r.name.as_str()).take(7).collect();
                done.push(format!("(this is \"{}\" already. Its pages: {}. Press one)", view.title, pages.join(", ")));
                broke = true;
                break;
            }
            let Some((step, row)) = aim(step, &view).map(|(s, r)| (s, r.clone())) else {
                if step.what == Do::GoTo {
                    match desk.go_to(&step.name) {
                        Ok(line) => {
                            gone_to.extend(line.split('"').nth(1).map(str::to_string));
                            on_step(&line);
                            done.push(line);
                            executed.push(step.clone());
                            acted += 1;
                            stale = true;
                            continue;
                        }
                        Err(Miss::Stop(why)) => end!(End::Stopped(why)),
                        Err(Miss::NoEffect(_)) => {}
                    }
                }
                note!("[plan] there is no \"{}\" here", step.name);
                // A page guessed on the way to a switch or a box that is here already.
                if step.what == Do::Press
                    && let Some(next) = steps.get(i + 1)
                    && matches!(next.what, Do::Turn(_) | Do::Set(_) | Do::Type(_))
                    && aim(next, &view).is_some()
                {
                    missed.push(step.name.clone());
                    continue;
                }
                // The end of the plan is not there any more: the page moved on, maybe all is done.
                if verdict == Verdict::Done
                    && acted > acted_before
                    && left_undone(&task, &done, &mut vec![step.name.clone()]).is_none()
                    && left_unwritten(&task, &done, &mut unwritten).is_none()
                    && finished(brain, &task, &done)
                {
                    end!(End::Done);
                }
                let at = here.as_ref().map_or("", |(at, _)| at.as_str());
                done.push(not_here(step, &task, &view, &seen, &visited, at));
                missed.push(step.name.clone());
                if let Do::Type(t) = &step.what
                    && !unwritten.iter().any(|(u, _)| u == t)
                {
                    unwritten.push((t.clone(), 0));
                }
                broke = true;
                break;
            };
            let mut step = step;
            // "tick off", "check off" a thing is to turn it on.
            if step.what == Do::Turn(false) && row.on == Some(false) && ticks_off(&task) {
                step.what = Do::Turn(true);
            }
            // Pressing a text box does nothing: the words come with the next step, or are asked for.
            if step.what == Do::Press && row.kind == Kind::Text {
                if i + 1 < steps.len() {
                    continue;
                }
                done.push(format!("(\"{}\" is a text box: type in it)", row.name));
                broke = true;
                break;
            }
            // "press Move to, press Work": a drop-down and the choice in it.
            if step.what == Do::Press
                && row.kind == Kind::Combo
                && let Some(next) = steps.get(i + 1)
                && next.what == Do::Press
                && row.choices.iter().any(|c| plain_words(c) == plain_words(&next.name))
            {
                step.what = Do::Set(next.name.clone());
                chosen = Some(i + 1);
            }
            // What was switched for this task stays as it is.
            if let Do::Turn(on) = step.what
                && changed.contains(&(Do::Turn(!on), row.name.clone()))
            {
                done.push(format!("(\"{}\" is done: leave it {})", row.name, if on { "off" } else { "on" }));
                if i + 1 == steps.len() && (verdict == Verdict::Done || (steps.len() == 1 && finished(brain, &task, &done))) {
                    end!(End::Done);
                }
                continue;
            }
            // A switch that shares no word with the task may be what it means ("mute": "Sound") or a slip.
            if matches!(step.what, Do::Turn(_)) && row.is_switch() && !stems(&row.name).iter().any(|w| stems(&task).contains(w)) && brain.can_say() && !part_of(brain, &task, &step) {
                done.push(format!("(\"{}\" is left alone: the task does not ask for that)", row.name));
                broke = true;
                break;
            }
            // "Star Your statement", when the mail is to be deleted.
            if step.what == Do::Press && acts_on_another(&row, &view) && brain.can_say() && !stems(&task).contains(&stems(&row.name)[0]) && !part_of(brain, &task, &step) {
                done.push(format!("(\"{}\" is left alone: the task does not ask for that)", row.name));
                if i + 1 < steps.len() {
                    continue;
                }
                broke = true;
                break;
            }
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
            if let Do::Type(text) = &step.what
                && means_nothing(text)
                && plain_words(&task).iter().any(|w| ["empty", "clear", "blank", "erase", "wipe", "remove", "delete"].contains(&w.as_str()))
            {
                step.what = Do::Clear;
            }
            if let Do::Type(text) = &step.what
                && let Some(what) = made_up(text, &format!("{task} {} {}", noted(&done), read_before(&read)), &view, row.tall)
            {
                done.push(format!("(\"{}\" was left alone: \"{}\" is made up. Find the real one first, on another page or window)", row.name, clip(&what, 40)));
                broke = true;
                break;
            }
            let refused = matches!(step.what, Do::Press | Do::Open)
                && !not_asked_for(&row.name, &task)
                && row.kind == Kind::Button
                && takes_away(&row.name)
                && plain_words(&row.name) != ["cancel"]
                && brain.can_say()
                && {
                    // what was opened last, and what the page is called
                    let last = done.iter().rev().find(|d| d.starts_with("pressed") || d.starts_with("opened")).and_then(|d| d.split('"').nth(1));
                    let open = [last.unwrap_or(""), &view.page].iter().filter(|s| !s.is_empty()).copied().collect::<Vec<_>>().join(", ");
                    // The first may be told in other words; one more must be what the task names.
                    let one_gone = done.iter().any(|d| d.starts_with("pressed") && d.split('"').nth(1).is_some_and(|n| takes_away(n) && plain_words(n) != ["cancel"]));
                    !named_to_go(&task, &row.name, last.unwrap_or("")) && (one_gone || !wants_gone(brain, &task, if open.is_empty() { &view.title } else { &open }, &row.name))
                };
            if matches!(step.what, Do::Press | Do::Open) && (refused || not_asked_for(&row.name, &task)) {
                // Said once: there is likely another way, where nothing is lost.
                let said = format!("(\"{}\" is left alone: the task does not ask for that)", row.name);
                if takes_away(&row.name) && !done.contains(&said) {
                    done.push(said);
                    let pages: Vec<&str> = view.rows.iter().filter(|r| r.leads_on() && !visited.contains(&r.name)).map(|r| r.name.as_str()).take(7).collect();
                    if !pages.is_empty() {
                        done.push(format!("(not looked at yet: {})", pages.join(", ")));
                    }
                    broke = true;
                    break;
                }
                if takes_away(&row.name) {
                    end!(End::Cant(need));
                }
                if acted > 0 {
                    done.push(format!("left \"{}\" to you", row.name));
                    end!(End::Done);
                }
                end!(End::Stopped(format!("Stopped before \"{}\"", row.name)));
            }
            // Words of the task that found no box go in before this is saved or sent.
            if step.what == Do::Press
                && commits(&row.name)
                && let Some(line) = left_unwritten(&task, &done, &mut unwritten).or_else(|| left_uncounted(&task, &done, &view, &mut counted))
            {
                asked.pop(); // the same steps are right once that is settled
                done.push(line);
                broke = true;
                break;
            }
            // Nor with boxes left empty on a page it opened itself: an event without a title, a mail to nobody.
            if step.what == Do::Press
                && commits(&row.name)
                && !told_empty.contains(&view.place())
                // what was typed just now is not in `view` yet
                && let typed = changed.iter().filter(|(w, _)| matches!(w, Do::Type(_))).map(|(_, n)| n.clone()).chain(first_boxes.iter().cloned()).collect::<Vec<_>>()
                && let empty = empty_boxes(&view, &typed)
                && !empty.is_empty()
            {
                told_empty.push(view.place());
                asked.pop();
                done.push(format!("(before \"{}\", still empty: \"{}\". Fill in what the task gives for it; leave the rest)", row.name, empty.join("\", \"")));
                broke = true;
                break;
            }
            // One thing was asked for, and this very change was made already, on another page.
            let changes = matches!(step.what, Do::Set(_) | Do::Type(_) | Do::Turn(_)) || (row.kind == Kind::Button && !row.leads_on());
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
                    executed.push(step.clone());
                    acted += 1;
                    // Typing changes nothing else that the next step could trip over.
                    if changes {
                        mutated_value = true;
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
        if acted == acted_before {
            no_progress_streak = no_progress_streak.saturating_add(1);
        } else {
            no_progress_streak = 0;
        }
        // Said to be done after pages were opened: looked over once, since "done" comes easily.
        // Fast path: clean single-turn completion with no misses skips the extra LLM check.
        if verdict == Verdict::Done && !broke {
            if let Some(line) = left_undone(&task, &done, &mut missed).or_else(|| left_unwritten(&task, &done, &mut unwritten)) {
                done.push(line);
            } else if doubted
                || (!stale && acted < 3)
                || (turns == 1 && !opened && mutated_value && acted > 0 && !asks_for_several(&task) && missed.is_empty() && unwritten.is_empty())
                || !brain.can_say()
                || finished(brain, &task, &done)
            {
                end!(End::Done);
            } else {
                doubted = true;
                no_progress_streak = no_progress_streak.saturating_add(1);
                done.push("(that is not all of the task yet: do what is missing)".into());
            }
        }
        let before = view.clone();
        // Give what was pressed a moment to show; for page navigations wait for the page body
        // itself (not just the browser URL bar) so we never feed a half-swapped page to the model.
        let wait = if stale { 550 * desk.patience() } else { 0 };
        match look_until(desk, &task, wait, &|v| page_changed(&before, v, opened)) {
            Some(v) => view = v,
            None => end!(End::Cant("the window went away".into())),
        }
        // A page is drawn in pieces: read until it says the same twice.
        if stale && page_changed(&before, &view, opened) {
            let still = Duration::from_millis(if opened { 50 } else { 20 });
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
            && found_nothing(&started, &view, &words)
        {
            done.push(format!("(\"{words}\" is not found: clear \"{name}\" and look through the whole list for a close name, or find where else \"{words}\" belongs: {})", view.rows.iter().filter(|r| r.leads_on()).map(|r| r.name.as_str()).take(6).collect::<Vec<_>>().join(", ")));
        }
        if stale {
            visited.extend(went.clone());
            here = went.map(|name| (name, view.clone()));
        }
    }
    end!(End::Cant("it was taking too many steps".into()))
}

/// Buttons of the window itself.
const CHROME: &[&str] = &["minimize", "maximize", "restore", "restore down", "system", "system menu", "scroll up", "scroll down", "line up", "line down", "page up", "page down"];

/// The rows worth showing for `task`: what can be used now, in the window's own order; in a
/// window with more than [`MAX_ROWS`], those that share words with the task first.
pub fn rows_of(controls: &[Control], task: &str) -> Vec<Row> {
    let asked: Vec<String> = plain_words(task).into_iter().filter(|w| w.len() > 2).collect();
    let fit = |c: &Control| {
        let words = plain_words(&c.name);
        asked.iter().filter(|a| words.iter().any(|w| w == *a || (a.len() > 3 && w.starts_with(a.as_str())))).count()
    };
    let listed = |k: Kind| matches!(k, Kind::ListItem | Kind::TreeItem);
    let closing = asked.iter().any(|w| ["close", "quit", "exit", "shut", "leave"].contains(&w.as_str()));
    let mut picked: Vec<(usize, usize)> = controls
        .iter()
        .enumerate()
        .filter(|(_, c)| !matches!(c.kind, Kind::List | Kind::Group) && c.enabled)
        .filter(|(_, c)| !(CHROME.contains(&normalize_name(&c.name).as_str())))
        .filter(|(_, c)| closing || !c.closes_window())
        .map(|(i, c)| (i, fit(c)))
        // A list item that is only the frame of a link or a button of the same name.
        .filter(|&(i, _)| {
            let c = &controls[i];
            !(c.kind == Kind::ListItem
                && controls.get(i + 1).is_some_and(|n| n.visible && c.name.starts_with(&n.name) && !n.name.is_empty() && n.rect.t >= c.rect.t - 2 && n.rect.b <= c.rect.b + 2 && matches!(n.kind, Kind::Link | Kind::Button)))
        })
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
    /// Work in this window, wherever it is; `None` = whichever is in front.
    pub window: Option<isize>,
    /// The only windows there are for this task, when it was given some.
    pub given: &'a [isize],
    /// What is in each of them, in a few names.
    gists: std::collections::HashMap<isize, String>,
    /// Windows found to have something of the task in them, once this one could not do it.
    wider: Vec<isize>,
    looked_wider: bool,
    alone: bool,
    /// The window last brought out from behind others.
    uncovered: Option<isize>,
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
        given: &'a [isize],
        takeover: &'a TakeoverHandle,
        extra_private: &'a [String],
        dry_run: bool,
        hands: Option<&'a mut dyn FnMut(Hand) -> Result<(), String>>,
        steer: &'a mut dyn FnMut() -> Result<Option<String>, String>,
    ) -> Self {
        Self { window: given.first().copied(), given, takeover, extra_private, dry_run, hands, steer, gists: Default::default(), wider: Vec::new(), looked_wider: false, alone: false, uncovered: None, snap: None, checked: None }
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
        // Told so only while the list is open.
        let feigned = self.snap.as_ref().map(|s| s.hwnd).filter(|&h| is_browser(h) && ground::say_active(h, true));
        if feigned.is_some() {
            std::thread::sleep(Duration::from_millis(60));
        }
        let picked = self.pick_from_list(c, want);
        if let Some(h) = feigned {
            ground::say_active(h, false);
        }
        picked
    }

    fn pick_from_list(&mut self, c: &mut Control, want: &str) -> Result<String, Miss> {
        let read = Read { window: self.window, state: false, whole: false };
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
        if offered.is_empty() {
            return Err(Miss::NoEffect(format!("\"{}\" did not open", c.name)));
        }
        Err(Miss::NoEffect(format!("\"{}\" has no {want}, only: {}", c.name, offered.join(", "))))
    }
}

/// `o` is one of the drop-down's own options: right under or over it, about as wide.
fn inside(combo: &Control, o: &Control) -> bool {
    let (a, b) = (combo.rect, o.rect);
    b.l >= a.l - 24 && b.r <= a.r + 24 && b.w() > 2
}

/// A browser, or an app made of one: it stops drawing, and telling of, a page nobody can see.
fn is_browser(hwnd: isize) -> bool {
    ground::window_class(windows::Win32::Foundation::HWND(hwnd as *mut _)).starts_with("Chrome_WidgetWin")
}

/// What a window is for and what it says, for someone in another one: its pages, what can be
/// filled in or pressed, then its words, those that speak of the task first.
fn gist_of(snap: &controls::Snapshot, task: &str) -> String {
    let rank = |k: Kind| match k {
        Kind::Tab => 0,
        Kind::Text | Kind::Combo => 1,
        Kind::Button | Kind::Check | Kind::Radio => 2,
        Kind::Link => 3,
        _ => 9,
    };
    let mut names: Vec<(u8, &str)> = Vec::new();
    for c in snap.controls.iter().filter(|c| c.visible && rank(c.kind) < 9 && !c.closes_window() && (2..=22).contains(&c.name.chars().count())) {
        if !names.iter().any(|(_, n)| *n == c.name) && !CHROME.contains(&normalize_name(&c.name).as_str()) {
            names.push((rank(c.kind), &c.name));
        }
    }
    // the first links of a page are its other pages
    names.iter_mut().filter(|n| n.0 == 3).take(5).for_each(|n| n.0 = 0);
    names.sort_by_key(|n| n.0);
    let names: Vec<String> = names.iter().take(7).map(|n| n.1.replace(['"', '(', ')'], " ")).collect();

    let asked = stems(task);
    let fits = |s: &str| stems(s).iter().filter(|w| asked.contains(w)).count();
    let mut says: Vec<(usize, String)> = snap.headings.iter().chain(&snap.texts).map(|t| (fits(t), t.clone())).collect();
    for c in snap.controls.iter().filter(|c| c.visible && matches!(c.kind, Kind::Link | Kind::ListItem)) {
        match (&c.value, fits(&c.name)) {
            (Some(v), n) => says.push((n, format!("{}: {v}", c.name))),
            (None, 0) => {}
            (None, n) => says.push((n, c.name.clone())),
        }
    }
    says.sort_by_key(|(n, _)| std::cmp::Reverse(*n));
    let says: Vec<String> = says.iter().take(MAX_FACTS).map(|(_, t)| clip(&t.replace(['\r', '\n', '|', '"'], " "), 50)).collect();
    let mut out = String::new();
    if !names.is_empty() {
        out.push_str(&format!(" ({})", names.join(", ")));
    }
    if !says.is_empty() {
        out.push_str(&format!(". It says: {}", says.join(" | ")));
    }
    out
}

impl WinDesk<'_> {
    /// Read once, and again whenever that window is worked in.
    fn gist(&mut self, hwnd: isize, task: &str) -> String {
        if let Some(g) = self.gists.get(&hwnd) {
            return g.clone();
        }
        let g = controls::read(Read { window: Some(hwnd), state: true, whole: false }, self.extra_private).map(|s| gist_of(&s, task)).unwrap_or_default();
        self.gists.insert(hwnd, g.clone());
        g
    }
}

impl Desk for WinDesk<'_> {
    fn look(&mut self, task: &str) -> Option<View> {
        // Once for each window it turns to: where the user puts it after that is theirs.
        if !self.given.is_empty() && self.uncovered != self.window && !self.dry_run {
            self.uncovered = self.window;
            if let Some(h) = self.window
                && is_browser(h)
                && ground::uncover(h)
            {
                std::thread::sleep(Duration::from_millis(150));
            }
        }
        let t = Instant::now();
        let snap = controls::read(Read { window: self.window, state: true, whole: false }, self.extra_private)?;
        let read_ms = t.elapsed().as_millis();
        if read_ms > 150 {
            note!("[plan] reading {} controls took {read_ms} ms", snap.controls.len());
        }
        let others = if self.alone {
            Vec::new()
        } else if !self.given.is_empty() {
            ground::list_all_windows(self.extra_private)
                .into_iter()
                .filter(|w| w.hwnd != snap.hwnd && self.given.contains(&w.hwnd))
                .map(|w| (clip(&w.title.replace('"', " "), 60), self.gist(w.hwnd, task)))
                .collect()
        } else {
            let words = plain_words(task);
            let named = |w: &ground::WinInfo| {
                let own = plain_words(&format!("{} {}", w.title, w.process.trim_end_matches(".exe")));
                words.iter().any(|x| x.len() > 3 && own.contains(x))
            };
            let open: Vec<_> = ground::list_windows(self.extra_private)
                .into_iter()
                .filter(|w| w.hwnd != snap.hwnd && (named(w) || self.wider.contains(&w.hwnd)))
                .take(4)
                .collect();
            open.into_iter().map(|w| (clip(&w.title.replace('"', " "), 60), self.gist(w.hwnd, task))).collect()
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
        self.gists.insert(snap.hwnd, gist_of(&snap, task));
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
            Do::Press | Do::GoTo | Do::Note => format!("pressed \"{name}\""),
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
            Do::Press | Do::GoTo | Do::Note => {
                self.press_it(&mut c, false)?;
            }
            Do::Open => self.press_it(&mut c, true)?,
            Do::Turn(on) => {
                if !c.toggle() && !c.press() {
                    self.click(&mut c, 1)?;
                }
                let end = Instant::now() + Duration::from_millis(400 * self.patience());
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

    fn alone(&mut self, yes: bool) {
        self.alone = yes;
    }

    fn go_to(&mut self, name: &str) -> Result<String, Miss> {
        if self.alone {
            return Err(Miss::NoEffect("this is done in this window".into()));
        }
        if !self.given.is_empty() {
            // The next steps simply go there; the keyboard stays where the user has it.
            let all: Vec<_> =
                ground::list_all_windows(self.extra_private).into_iter().filter(|w| self.given.contains(&w.hwnd)).collect();
            let title = |w: &ground::WinInfo| clip(&w.title.replace('"', " "), 60);
            let titles: Vec<String> = all.iter().map(title).collect();
            let Some(i) = which(name, titles.iter().map(String::as_str)) else {
                return Err(Miss::NoEffect(format!("no window \"{name}\"")));
            };
            self.window = Some(all[i].hwnd);
            return Ok(format!("went to \"{}\"", titles[i]));
        }
        let Some(w) = ground::find_window_to_focus(name.trim_end_matches('\u{2026}'), self.extra_private) else {
            return Err(Miss::NoEffect(format!("no window \"{name}\"")));
        };
        if !self.dry_run && !ground::bring_to_front(w.h()) {
            return Err(Miss::NoEffect(format!("\"{name}\" did not come to the front")));
        }
        Ok(format!("went to \"{}\"", clip(&w.title, 60)))
    }

    fn look_wider(&mut self, task: &str) -> bool {
        if self.alone || !self.given.is_empty() || self.looked_wider {
            return false;
        }
        self.looked_wider = true;
        // Words that are on every window say nothing about where the task belongs.
        const ANYWHERE: &[&str] = &["open", "clos", "sear", "menu", "back", "show", "turn", "make", "plea", "file", "edit", "view", "help", "more", "home", "wind"];
        let asked: Vec<String> = stems(task).into_iter().filter(|w| !ANYWHERE.contains(&w.as_str())).collect();
        let front = self.snap.as_ref().map(|s| s.hwnd);
        for w in ground::list_windows(self.extra_private).into_iter().filter(|w| Some(w.hwnd) != front).take(6) {
            let Some(s) = controls::read(Read { window: Some(w.hwnd), state: true, whole: false }, self.extra_private) else { continue };
            let has = |t: &str| stems(t).iter().any(|x| asked.contains(x));
            if s.controls.iter().any(|c| c.visible && c.name.len() < 40 && has(&c.name)) || s.headings.iter().any(|h| has(h)) {
                self.gists.insert(w.hwnd, gist_of(&s, task));
                self.wider.push(w.hwnd);
            }
        }
        !self.wider.is_empty()
    }

    /// A browser page behind another window is slowed down by the browser: about one look a second.
    fn patience(&self) -> u64 {
        let behind = self.snap.as_ref().is_some_and(|s| !self.given.is_empty() && is_browser(s.hwnd) && ground::is_covered(s.hwnd));
        if behind { 4 } else { 1 }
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
        /// A window behind this one, found by looking wider.
        behind: Option<&'static str>,
        found: bool,
    }

    impl Fake {
        fn new(pages: Vec<(&'static str, Vec<Row>)>) -> Self {
            Self { page: pages[0].0, pages, log: vec![], steer: VecDeque::new(), behind: None, found: false }
        }
    }

    impl Desk for Fake {
        fn look(&mut self, _: &str) -> Option<View> {
            let rows = self.pages.iter().find(|p| p.0 == self.page)?.1.clone();
            let others = self.behind.filter(|_| self.found).map(|w| (w.to_string(), " (Tasks). It says: Total $79".to_string()));
            Some(View { title: self.page.into(), rows, page: String::new(), texts: vec![], others: others.into_iter().collect() })
        }
        fn act(&mut self, step: &Step, row: &Row) -> Result<String, Miss> {
            let line = format!("{:?} {}", step.what, row.name);
            self.log.push(line.clone());
            if let Do::Type(t) = &step.what {
                for (_, rows) in &mut self.pages {
                    rows.iter_mut().filter(|r| r.name == row.name && r.value.is_some()).for_each(|r| r.value = Some(t.clone()));
                }
            }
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
        fn go_to(&mut self, name: &str) -> Result<String, Miss> {
            let Some(w) = self.behind.filter(|w| *w == name) else { return Err(Miss::NoEffect("none".into())) };
            self.page = w;
            Ok(format!("went to {w}"))
        }
        fn look_wider(&mut self, _: &str) -> bool {
            self.behind.is_some() && !std::mem::replace(&mut self.found, true)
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
    fn what_was_noted_in_one_window_may_be_typed_in_another() {
        let (_, steps, _) = parse("need: the total\nnote: the total is $79210\ngo to \"Mail\"");
        assert_eq!(steps[0], Step { what: Do::Note, name: "the total is $79210".into() });
        let mut d = Fake::new(vec![("Mail", vec![row(Kind::Text, "Message"), row(Kind::Button, "Pay $79210")])]);
        let answers = ["need: it\nnote: the total is $79210\ntype in \"Message\": $79210\ndone"];
        let (out, _) = go("put the total in the mail", &mut d, &answers);
        assert_eq!((out.end, d.log.len()), (End::Done, 1));
        // the same number from nowhere is not typed
        let mut d = Fake::new(vec![("Mail", vec![row(Kind::Text, "Message")])]);
        go("put the total in the mail", &mut d, &["need: it\ntype in \"Message\": $79210\ndone", "need: it\ncant"]);
        assert!(d.log.is_empty());
    }

    #[test]
    fn what_a_step_did_not_find_is_told_where_it_was_and_not_forgotten() {
        let pages = || {
            vec![
                ("Inbox", vec![row(Kind::Link, "Bank mail"), row(Kind::Button, "Star Bank mail"), row(Kind::Button, "Star Trip mail")]),
                ("Bank mail", vec![row(Kind::Button, "Inbox"), row(Kind::Check, "Offers")]),
            ]
        };
        let answers = [
            "need: the star\nopen \"Bank mail\"\npress \"Star\"",
            "need: offers\nturn off \"Offers\"\nturn on \"Offers\"\ndone",
            "need: the star\npress \"Inbox\"\npress \"Star Bank mail\"\ndone",
        ];
        let mut d = Fake::new(pages());
        let (out, asked) = go("star the bank mail and turn on the offers", &mut d, &answers);
        assert!(asked[1].contains("go back to \"Inbox\" and use \"Star Bank mail\""), "{}", asked[1]);
        assert!(asked[2].contains("\"Star\" was never done"), "{}", asked[2]);
        assert_eq!((out.end, d.log.last().unwrap().as_str()), (End::Done, "Press Star Bank mail"));
    }

    #[test]
    fn nothing_is_cancelled_that_the_task_wants_kept() {
        assert!(not_asked_for("Cancel order 1038, Webcam", "add a task to return the webcam"));
        assert!(!not_asked_for("Cancel order 1038, Webcam", "cancel the webcam order"));
        assert!(!not_asked_for("Cancel", "add a task"));
        let mut d = Fake::new(vec![("Orders", vec![row(Kind::Button, "Cancel order 1038"), row(Kind::Text, "New task")])]);
        let answers = ["need: it\npress \"Cancel order 1038\"\ndone", "need: the task\ntype in \"New task\": return it\ndone"];
        let (out, asked) = go("add a task to return it", &mut d, &answers);
        assert!(asked[1].contains("is left alone"));
        assert_eq!((out.end, d.log.len()), (End::Done, 1));
    }

    #[test]
    fn another_window_is_looked_for_when_this_one_can_not_do_it() {
        let pages = || vec![("Shop", vec![row(Kind::Button, "Buy"), row(Kind::Button, "Help")]), ("Desk", vec![row(Kind::Text, "New task"), row(Kind::Button, "Add")])];
        let answers = ["need: tasks\ncant", "need: tasks\ngo to \"Desk\"\ntype in \"New task\": pay $79\npress \"Add\"\ndone"];
        let mut d = Fake::new(pages());
        d.behind = Some("Desk");
        let (out, asked) = go("add a task to pay the total", &mut d, &answers);
        assert!(!asked[0].contains("Other windows") && asked[1].contains("\"Desk\" (Tasks). It says: Total $79"));
        assert_eq!((out.end, d.log.len()), (End::Done, 2));
        let mut d = Fake::new(pages());
        assert_eq!(go("add a task to pay the total", &mut d, &answers[..1]).0.end, End::Cant("tasks".into()));
    }

    #[test]
    fn a_guess_on_the_way_is_skipped_when_the_goal_is_here() {
        let mut d = Fake::new(vec![("Account", vec![row(Kind::Check, "Email me offers"), row(Kind::Link, "Contact us")])]);
        d.pages[0].1[0].on = Some(true);
        let (out, asked) = go("stop the offer emails", &mut d, &["need: it\npress \"Email preferences\"\nturn off \"Offer emails\"\ndone"]);
        assert_eq!((out.end, d.log, asked.len()), (End::Done, vec!["Turn(false) Email me offers".to_string()], 1));
    }

    #[test]
    fn it_does_not_undo_its_own_switch() {
        let mut d = Fake::new(vec![("Tasks", vec![row(Kind::Check, "Renew passport"), row(Kind::Button, "Add")])]);
        go("tick the passport off my list", &mut d, &["need: it\nturn off \"Renew passport\"", "need: it\nturn off \"Renew passport\"\ndone"]);
        assert_eq!(d.log, ["Turn(true) Renew passport"]);
    }

    #[test]
    fn giving_up_in_one_window_points_at_the_other() {
        let view = View { others: vec![("Shop".into(), " (Cart, Account). It says: Lamp: $31".into())], ..View::default() };
        assert!(look_further("dark theme", &view, &[], &[]).contains("in the other window, \"Shop\": behind Cart, Account."));
        assert!(!look_further("dark theme", &view, &[], &["Shop".into()]).contains("Shop"));
        assert_eq!(parse("need: it\nset \"Theme\" to \"Dark\" (if there is one)").1[0].what, Do::Set("Dark".into()));
    }

    #[test]
    fn a_button_beside_the_link_needs_no_page() {
        let rows = vec![row(Kind::Link, "Bank: Your statement is ready"), row(Kind::Button, "Star Your statement is ready"), row(Kind::Button, "Print")];
        let mut d = Fake::new(vec![("Inbox", rows)]);
        go("star it", &mut d, &["need: it\npress \"Bank: Your statement is ready\"\npress \"Star Your statement is ready\"\ndone"]);
        assert_eq!(d.log, ["Press Star Your statement is ready"]);
        // the second one too, after the first was pressed
        let rows = ["Trip to Oslo", "New office keys"].iter().flat_map(|t| [row(Kind::Link, &format!("Nora: {t}")), row(Kind::Button, &format!("Star {t}"))]).collect();
        let mut d = Fake::new(vec![("Inbox", rows)]);
        let both = "need: both\npress \"Nora: Trip to Oslo\"\npress \"Star Trip to Oslo\"\npress \"Nora: New office keys\"\npress \"Star New office keys\"\ndone";
        go("star both", &mut d, &[both]);
        assert_eq!(d.log, ["Press Star Trip to Oslo", "Press Star New office keys"]);
        // a toolbar's button is for whatever is open: the link first
        let v = View { rows: vec![row(Kind::Link, "Bank: Your statement is ready"), row(Kind::Button, "Print")], ..View::default() };
        assert!(!has_its_own_button("print the bank mail", &press("Bank: Your statement is ready"), Some(&press("Print")), &v));
    }

    #[test]
    fn a_value_that_is_a_switch_is_turned_on() {
        let v = View { rows: vec![row(Kind::Check, "Email me offers"), row(Kind::Check, "Dark theme")], ..View::default() };
        let (step, _) = aim(&Step { what: Do::Set("Dark".into()), name: "Theme".into() }, &v).unwrap();
        assert_eq!((step.what, step.name.as_str()), (Do::Turn(true), "Dark theme"));
        assert!(near("Night mode", "make the shop dark", &v).contains("Dark theme"));
    }

    #[test]
    fn what_is_deleted_is_checked_against_the_task() {
        let page = || vec![("Dentist", vec![row(Kind::Button, "Delete event"), row(Kind::Button, "Save")])];
        let answers = ["need: it\npress \"Delete event\"\ndone", "no", "need: it\npress \"Save\"\ndone"];
        let mut d = Fake::new(page());
        go("move the dentist to Friday and cancel the order", &mut d, &answers);
        assert_eq!(d.log, ["Press Save"]);
        let mut d = Fake::new(page());
        go("delete the dentist", &mut d, &["need: it\npress \"Delete event\"\ndone", "yes", "yes"]);
        assert_eq!(d.log, ["Press Delete event"]);
    }

    #[test]
    fn other_words_for_the_same_button() {
        assert_eq!(which("Remove", ["Save", "Delete event", "Close"].into_iter()), Some(1));
        assert_eq!(which("Add to basket", ["Cart", "Add to cart"].into_iter()), Some(1));
        assert_eq!(which("Offer emails", ["Email me offers", "Dark theme"].into_iter()), Some(0));
        assert_eq!(which("Remove", ["Delete milk", "Delete bread"].into_iter()), None);
        assert_eq!(which("Undo", ["Delete", "Redo"].into_iter()), None);
        assert_eq!(which("Move to folder", ["Move", "Move to", "Reply"].into_iter()), Some(1));
    }

    #[test]
    fn a_rows_button_must_be_what_the_task_asks_for() {
        let rows = vec![row(Kind::Link, "Bank: Your statement is ready"), row(Kind::Button, "Star Your statement is ready"), row(Kind::Button, "New message")];
        let v = View { rows: rows.clone(), ..View::default() };
        assert!(acts_on_another(&rows[1], &v) && !acts_on_another(&rows[2], &v));
        let mut d = Fake::new(vec![("Inbox", rows)]);
        go("delete the statement", &mut d, &["need: it\npress \"Star Your statement is ready\"\ndone", "no", "need: it\ncant"]);
        assert!(d.log.is_empty());
    }

    #[test]
    fn what_the_task_names_may_go() {
        let task = "move the dentist to Friday, then cancel the webcam order";
        assert!(named_to_go(task, "Cancel order 1038, Webcam", "Orders"));
        assert!(named_to_go("cancel all of my orders", "Cancel order 1038, Webcam", "") && !named_to_go("cancel all of my orders", "Delete account", ""));
        assert!(!named_to_go(task, "Delete event", "Dentist, Tuesday 09:00") && !named_to_go(task, "Delete dentist", ""));
        assert!(named_to_go("delete the dentist from my calendar", "Delete event", "Dentist, Tuesday 09:00"));
        assert!(!named_to_go("delete the note and keep the lamp", "Remove lamp", "Lamp"));
    }

    #[test]
    fn settings_may_be_under_the_account() {
        let v = View { rows: vec![row(Kind::Link, "Shop"), row(Kind::Link, "Account"), row(Kind::Text, "Account number")], ..View::default() };
        assert_eq!(aim(&press("Settings"), &v).unwrap().0.name, "Account");
        assert!(aim(&press("Print"), &v).is_none());
    }

    #[test]
    fn words_that_found_no_box_are_not_forgotten() {
        let mut d = Fake::new(vec![("New event", vec![row(Kind::Text, "Title"), row(Kind::Button, "Save")])]);
        let answers = [
            "need: it\ntype in \"Event name\": Lunch with Mia\npress \"Save\"\ndone",
            "need: save\npress \"Save\"\ndone",
            "need: the name\ntype in \"Title\": Lunch with Mia\npress \"Save\"\ndone",
        ];
        let (out, asked) = go("plan lunch with Mia", &mut d, &answers);
        assert!(asked[1].contains("\"Lunch with Mia\" goes in one of these, \"Title\"") && asked[2].contains("\"Lunch with Mia\" was never put anywhere"));
        assert_eq!((out.end, d.log.len()), (End::Done, 2));
    }

    #[test]
    fn what_was_missed_is_matched_as_a_whole() {
        let done = ["pressed \"Cart\"".to_string()];
        assert!(left_undone("put a lamp in the cart", &done, &mut vec!["Add to basket".into()]).is_some());
        let done = ["pressed \"Add to cart\"".to_string()];
        assert!(left_undone("put a lamp in the cart", &done, &mut vec!["Add to basket".into()]).is_none());
        let done = ["pressed \"Cancel order 1022, Keyboard\"".to_string()];
        assert!(left_undone("cancel my keyboard order", &done, &mut vec!["Cancel".into()]).is_none());
    }

    #[test]
    fn a_number_of_the_task_is_not_forgotten() {
        let page = || vec![("Notebook", vec![row(Kind::Text, "Quantity"), row(Kind::Button, "Add to cart")])];
        let page_of = |mut d: Fake| { d.pages.insert(0, ("Shop", vec![row(Kind::Link, "Notebook"), row(Kind::Button, "Help")])); d.page = "Shop"; d };
        let answers = ["need: it\npress \"Add to cart\"\ndone", "need: two\ntype in \"Quantity\": 2\npress \"Add to cart\"\ndone"];
        let mut d = page_of(Fake::new(page()));
        let (_, asked) = go("add two notebooks to my cart", &mut d, &["need: it\npress \"Notebook\"", answers[0], answers[1]]);
        assert!(asked[2].contains("put 2 in \"Quantity\" first"));
        assert_eq!(d.log.len(), 3);
        let mut d = Fake::new(vec![("Shop", vec![row(Kind::Link, "Notebook"), row(Kind::Button, "Help")]), page().remove(0)]);
        let (_, asked) = go("put a notebook in my cart for Ida, 9 Hill Lane", &mut d, &["need: it\npress \"Notebook\"", answers[0]]);
        assert_eq!((asked.len(), d.log.len()), (2, 2));
        let mut d = Fake::new(page());
        assert_eq!(go("add a notebook to my cart", &mut d, &answers[..1]).1.len(), 1);
    }

    #[test]
    fn a_box_the_task_names_is_looked_for_elsewhere() {
        let v = View { rows: vec![row(Kind::Text, "Message"), row(Kind::Tab, "Settings")], ..View::default() };
        let step = |name: &str| Step { what: Do::Type("$79".into()), name: name.into() };
        let said = |name: &str| not_here(&step(name), "write the total in the signature of my mails", &v, &[], &[], "");
        assert!(said("Signature").contains("behind \"Settings\""), "{}", said("Signature"));
        assert!(said("Body").contains("goes in one of these, \"Message\""));
    }

    #[test]
    fn a_second_thing_goes_only_when_it_is_named() {
        let page = || vec![("Standup", vec![row(Kind::Button, "Delete event"), row(Kind::Link, "Dentist")]), ("Dentist", vec![row(Kind::Button, "Delete event"), row(Kind::Button, "Save")])];
        let mut d = Fake::new(page());
        // the model would say yes to both
        let answers = ["need: it\npress \"Delete event\"", "yes", "need: more\npress \"Dentist\"\npress \"Delete event\"", "need: it\ndone"];
        go("cancel the standup but keep my orders", &mut d, &answers);
        assert_eq!(d.log, ["Press Delete event", "Press Dentist"]);
    }

    #[test]
    fn going_to_the_window_it_is_in_names_its_pages() {
        let mut d = Fake::new(vec![("Shop", vec![row(Kind::Link, "Products"), row(Kind::Button, "Help")]), ("Products", vec![row(Kind::Button, "Lamp")])]);
        let (_, asked) = go("get the lamp", &mut d, &["need: it\ngo to \"Shop\"", "need: it\ngo to \"Shop\"\npress \"Products\"\npress \"Lamp\"\ndone"]);
        assert!(asked[1].contains("this is \"Shop\" already. Its pages: Products."));
        assert_eq!(d.log, ["Press Products", "Press Lamp"]);
    }

    #[test]
    fn a_plan_that_goes_back_and_forth_is_cut() {
        let said = format!("need: it\n{}", "press \"Help\"\npress \"Shop\"\n".repeat(9));
        assert_eq!(parse(&said).1, [press("Help"), press("Shop")]);
    }

    #[test]
    fn what_the_task_names_is_opened_before_giving_up() {
        let shop = || vec![("Shop", vec![row(Kind::Link, "Water bottle"), row(Kind::Link, "Desk lamp")]), ("Water bottle", vec![row(Kind::Combo, "Color"), row(Kind::Button, "Add to cart")])];
        let mut d = Fake::new(shop());
        go("add two water bottles, the steel ones", &mut d, &["need: steel\ncant", "need: it\nset \"Color\" to Steel\npress \"Add to cart\"\ndone"]);
        assert_eq!(d.log[0], "Press Water bottle");
        let mut d = Fake::new(shop());
        assert!(matches!(go("book a flight", &mut d, &["need: flights\ncant", "need: flights\ncant"]).0.end, End::Cant(_)));
        assert!(d.log.is_empty());
    }

    #[test]
    fn what_a_page_said_is_known_on_the_next() {
        let read = vec![("\"Trip\"".to_string(), "Seat 14, coach 3 | From Rail Pass".to_string())];
        let before = read_before(&read);
        let q = question(&View { title: "New message".into(), ..View::default() }, "mail Tor my seat", &[], &before);
        assert!(q.contains("Read before, on \"Trip\": Seat 14, coach 3"));
        assert!(made_up("Your seat is 14", &format!("mail Tor my seat {before}"), &View::default(), true).is_none());
        assert!(made_up("Your seat is 27", &format!("mail Tor my seat {before}"), &View::default(), true).is_some());
    }

    #[test]
    fn a_task_for_two_windows_is_done_part_by_part() {
        struct Splits(Script, &'static str, Vec<String>);
        impl Brain for Splits {
            fn answer(&mut self, m: &[(&str, &str)]) -> Result<String, String> {
                self.0.answer(m)
            }
            fn split(&mut self, m: &[(&str, &str)], grammar: &str) -> Option<String> {
                self.2.push(format!("{}\n{grammar}", m.last().unwrap().1));
                Some(self.1.into())
            }
        }
        let desk = || {
            let mut d = Fake::new(vec![("Shop", vec![row(Kind::Link, "Cart"), row(Kind::Button, "Total $79")]), ("Desk", vec![row(Kind::Text, "New task"), row(Kind::Button, "Add")])]);
            (d.behind, d.found) = (Some("Desk"), true);
            d
        };
        let answers = ["need: it\nnote: the total is $79\ndone", "need: the task\ntype in \"New task\": pay $79\npress \"Add\"\ndone"];
        let mut d = desk();
        let mut b = Splits(Script(answers.into(), vec![]), "in \"Shop\": find the total\nin \"Desk\": add a task to pay the total\nin \"Shop\": keep my orders", vec![]);
        let out = run("add a task to pay the total, but keep my orders", &mut d, &mut b, &mut |_| {});
        assert!(b.2[0].contains("\"Shop\": Cart\n\"Desk\": Tasks") && b.2[0].contains("(\"Shop\" | \"Desk\")"), "{}", b.2[0]);
        assert_eq!(out.done, ["noted: the total is $79", "went to Desk", "Type(\"pay $79\") New task", "Press Add"]);
        assert!(b.0.1[1].contains("Task: add a task to pay the total (known: the total is $79)\nNothing is done yet."), "{}", b.0.1[1]);
        assert_eq!(out.end, End::Done);
        // two things for one address go in one message
        let mut b = Splits(Script([].into(), vec![]), "in \"Desk\": ask a@b.no if she wants it\nin \"Shop\": find what it costs\nin \"Desk\": tell a@b.no what it costs", vec![]);
        let parts = parts_of("ask", &mut desk(), &mut b).unwrap();
        assert_eq!((parts.len(), parts[1].1.as_str()), (2, "ask a@b.no if she wants it, and in the same message tell a@b.no what it costs"));
        // one window's work is the task in its own words
        let mut b = Splits(Script([answers[1]].into(), vec![]), "in \"Desk\": add it", vec![]);
        let out = run("add a task to pay $79", &mut desk(), &mut b, &mut |_| {});
        assert!(b.0.1[0].contains("Task: add a task to pay $79\n") && out.done[0] == "went to Desk");
    }

    #[test]
    fn a_form_it_opened_is_not_ended_with_empty_boxes_unseen() {
        let text = |name: &str| Row { value: Some(String::new()), ..row(Kind::Text, name) };
        let form = || vec![text("Title"), text("Time"), row(Kind::Button, "Save")];
        let mut d = Fake::new(vec![("Calendar", vec![row(Kind::Button, "New event"), row(Kind::Button, "Print")]), ("New event", form())]);
        let answers = [
            "need: it\npress \"New event\"",
            "need: time\ntype in \"Time\": 15:00\npress \"Save\"\ndone",
            "need: title\ntype in \"Title\": Call with Ida\npress \"Save\"\ndone",
        ];
        let (out, asked) = go("plan a call with Ida at 15:00", &mut d, &answers);
        assert!(asked[2].contains("still empty: \"Title\""), "{}", asked[2]);
        assert_eq!((out.end, d.log.last().unwrap().as_str()), (End::Done, "Press Save"));
        // a form that was there already is the user's
        let mut d = Fake::new(vec![("New event", form())]);
        assert_eq!(go("set the time to 15:00 and save", &mut d, &["need: it\ntype in \"Time\": 15:00\npress \"Save\"\ndone"]).1.len(), 1);
    }

    #[test]
    fn a_choice_pressed_after_its_drop_down_is_set() {
        let mut d = Fake::new(vec![("Mail", vec![Row { choices: vec!["Inbox".into(), "Work".into()], ..row(Kind::Combo, "Move to") }, row(Kind::Button, "Reply")])]);
        go("move it to work", &mut d, &["need: it\npress \"Move to folder\"\npress \"Work\"\ndone"]);
        assert_eq!(d.log, ["Set(\"Work\") Move to"]);
    }

    #[test]
    fn a_thing_ticked_off_is_turned_on() {
        let mut d = Fake::new(vec![("Tasks", vec![row(Kind::Check, "Renew passport"), row(Kind::Button, "Add")])]);
        go("tick the passport off my list", &mut d, &["need: it\nturn off \"Renew passport\"\ndone"]);
        assert_eq!(d.log, ["Turn(true) Renew passport"]);
        assert!(ticks_off("mark the milk as done") && !ticks_off("turn off the sound"));
    }

    #[test]
    fn a_switch_the_task_does_not_speak_of_is_asked_about() {
        let mut d = Fake::new(vec![("Settings", vec![row(Kind::Check, "Sound"), row(Kind::Check, "Preview pane")])]);
        d.pages[0].1[0].on = Some(true);
        let answers = ["need: pane\nturn off \"Sound\"\nturn on \"Preview pane\"\ndone", "no", "need: pane\nturn on \"Preview pane\"\ndone"];
        let (out, _) = go("show the preview pane", &mut d, &answers);
        assert_eq!((out.end, d.log), (End::Done, vec!["Turn(true) Preview pane".to_string()]));
    }

    #[test]
    fn a_note_of_nothing_is_no_note() {
        assert!(says_nothing("the total is not shown here, so I can\u{2019}t proceed").is_some());
        assert!(says_nothing("Seat 14, coach 3").is_none());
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
        assert!(!not_asked_for("Send", "let bob@x.org know I am late"));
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
        let up = |text: &str, task: &str| made_up(text, task, &v, false).is_some();
        assert!(up("ann.lee@example.com", "order for Ann Lee"));
        assert!(!up("ann@lee.com", "email ann@lee.com"));
        assert!(up("1234567", "order for Ann"));
        assert!(!up("907-555-0142", "my number is 907 555 0142"));
        assert!(!up("555-0100", "copy the number"));
        assert!(up("I will be 10 minutes late", "tell Bob I am late"));
        assert!(!up("I will be 10 minutes late", "tell Bob I am ten minutes late"));
        assert!(up("Pay $240 total", "make a task to pay the total"));
        assert!(!up("2", "two nights"));
        assert!(up("0", "empty the amount"));
        assert!(up("Kim", "remember who I am"));
        assert!(up("(leave blank)", "leave the name blank"));
        assert!(made_up("You are the best", "write mom something nice", &v, true).is_none());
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

    #[test]
    fn escalation_rescues_stuck_loop_and_short_prompt_is_compact() {
        assert_eq!(preamble_for(true).len(), 1);
        assert!(
            preamble_for(true)[0].1.len() * 4
                < preamble_for(false).iter().map(|(_, t)| t.len()).sum::<usize>()
        );

        struct StuckBrain {
            escalated: bool,
            recorded: usize,
        }
        impl Brain for StuckBrain {
            fn answer(&mut self, _: &[(&str, &str)]) -> Result<String, String> {
                Ok("need: orders\npress \"Wrong\"".into())
            }
            fn escalate(&mut self, _: &[(&str, &str)]) -> Option<Result<String, String>> {
                self.escalated = true;
                Some(Ok("need: save\npress \"Save\"\ndone".into()))
            }
            fn on_turn(&mut self, _: &str, _: &str, _: &str, _: u128) {
                self.recorded += 1;
            }
        }
        let mut d = Fake::new(vec![("App", vec![row(Kind::Button, "Wrong"), row(Kind::Button, "Save")])]);
        let mut b = StuckBrain { escalated: false, recorded: 0 };
        let out = run("save it", &mut d, &mut b, &mut |_| {});
        assert_eq!(out.end, End::Done);
        assert!(b.escalated);
        assert!(b.recorded >= 2);
        assert_eq!(d.log.last().map(String::as_str), Some("Press Save"));
    }

    #[test]
    fn url_bar_change_alone_does_not_count_as_new_page_and_distinctive_link_matches() {
        let mut url_row = row(Kind::Text, "Harbor Shop");
        url_row.value = Some("http://127.0.0.1/#shop".into());
        let mut mouse = row(Kind::Link, "Wireless mouse");
        mouse.value = Some("$24".into());
        let mut cam = row(Kind::Link, "Webcam");
        cam.value = Some("$48".into());
        let before = View {
            title: "Harbor Shop".into(),
            page: "Products".into(),
            rows: vec![url_row.clone(), mouse, cam],
            texts: vec![],
            others: vec![],
        };
        let mut half = before.clone();
        half.rows[0].value = Some("http://127.0.0.1/#account".into());
        assert!(!page_changed(&before, &half, true), "URL bar alone is not a rendered page");

        let mut loaded = half.clone();
        loaded.page = "Account".into();
        assert!(page_changed(&before, &loaded, true));

        assert_eq!(named_in_task("put a white mouse in my cart", &before, &[]).as_deref(), Some("Wireless mouse"));
        assert_eq!(named_in_task("book me a flight to Oslo", &before, &[]), None);
    }

    #[test]
    fn a_replay_that_stops_half_way_does_not_have_its_button_pressed_again() {
        let step = |op: &str, name: &str| crate::playbook::CompiledStep { op: op.into(), name: name.into(), value: "x".into() };
        let button = |name: &str| row(Kind::Button, name);
        let mut d = Fake::new(vec![("List", vec![button("Add"), button("Close")])]);
        let steps = [step("press", "Add"), step("press", "Export")];
        let said = replay_compiled("add one and export", &steps, &mut d, &mut |_| {}).unwrap_err();
        assert!(said.contains(LEFT_OFF) && said.contains("Export"), "{said}");
        let mut d = Fake::new(vec![("List", vec![button("Add")])]);
        assert_eq!(replay_compiled("export", &[step("press", "Export")], &mut d, &mut |_| {}), Ok(None), "nothing done yet: worked out anew");
    }

    #[test]
    fn compiled_uia_playbook_replays_with_zero_model_calls() {
        let mut d = Fake::new(vec![
            ("Shop", vec![row(Kind::Link, "Account")]),
            ("Account", vec![row(Kind::Check, "Dark theme")]),
        ]);
        let steps = vec![
            crate::playbook::CompiledStep { op: "press".into(), name: "Account".into(), value: String::new() },
            crate::playbook::CompiledStep { op: "turn_on".into(), name: "Dark theme".into(), value: String::new() },
        ];
        let done = replay_compiled("turn on dark theme", &steps, &mut d, &mut |_| {}).unwrap().unwrap();
        assert_eq!(done.len(), 2);
        assert_eq!(d.log, ["Press Account", "Turn(true) Dark theme"]);
    }

    #[test]
    fn subsidy_rescues_suspect_split_and_hallucinated_first_step() {
        let wins = vec![
            ("Harbor Shop".to_string(), "Shop, Cart, Orders".to_string()),
            ("Harbor Desk".to_string(), "Mail, Calendar, Tasks".to_string()),
        ];
        // Dropping the second window on a cross-window fact transfer is caught
        assert!(split_looks_suspect(
            "mail nora@lind.no the total of my cart",
            &wins,
            &[("Harbor Shop".into(), "mail nora@lind.no the total of my cart".into())],
        ));
        // Valid 2-window split is accepted with zero subsidy
        assert!(!split_looks_suspect(
            "mail nora@lind.no the total of my cart",
            &wins,
            &[
                ("Harbor Shop".into(), "find the total of my cart".into()),
                ("Harbor Desk".into(), "mail nora@lind.no the total of my cart".into()),
            ],
        ));
        // Impossible task in first window is NOT suspect
        assert!(!split_looks_suspect(
            "order a pizza",
            &wins,
            &[("Harbor Shop".into(), "order a pizza".into())],
        ));

        // Pre-execution hallucination intercept rescues Turn 1 immediately & records subsidy pair
        struct HallucinatingBrain {
            subsidies: Vec<(String, String, String)>,
        }
        impl Brain for HallucinatingBrain {
            fn answer(&mut self, _: &[(&str, &str)]) -> Result<String, String> {
                Ok("need: dark\nturn on \"Ghost Switch\"\ndone".into())
            }
            fn escalate(&mut self, _: &[(&str, &str)]) -> Option<Result<String, String>> {
                Some(Ok("need: dark\nturn on \"Dark theme\"\ndone".into()))
            }
            fn on_subsidy(&mut self, kind: &str, _: &str, local: &str, chosen: &str, _: u128) {
                self.subsidies.push((kind.into(), local.into(), chosen.into()));
            }
        }
        let mut d = Fake::new(vec![("Account", vec![row(Kind::Check, "Dark theme"), row(Kind::Button, "Delete account")])]);
        let mut b = HallucinatingBrain { subsidies: Vec::new() };
        let out = run("turn on dark theme", &mut d, &mut b, &mut |_| {});
        assert_eq!(out.end, End::Done);
        assert_eq!(d.log, ["Turn(true) Dark theme"]);
        assert_eq!(b.subsidies.len(), 1);
        assert_eq!(b.subsidies[0].0, "subsidy");
        assert!(b.subsidies[0].1.contains("Ghost Switch"));
        assert!(b.subsidies[0].2.contains("Dark theme"));
    }
}

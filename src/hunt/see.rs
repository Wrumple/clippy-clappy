//! What the program under test shows: a reading of its front window that can be compared with
//! another, the screen it is, and what there is to try on it.

use super::app::{App, Win};
use super::step::{Step, Target};
use crate::capture::{Image, Rect};
use crate::controls::{self, Control, Kind, Label, Read};
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// A control as read, apart from the live object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Thing {
    pub kind: Kind,
    pub name: String,
    pub id: String,
    pub rect: Rect,
    pub visible: bool,
    pub enabled: bool,
    pub value: Option<String>,
    pub on: Option<bool>,
    pub toggles: bool,
}

impl Thing {
    fn of(c: &Control) -> Self {
        Self {
            kind: c.kind,
            name: c.name.clone(),
            id: lasting_id(&c.id),
            rect: c.rect,
            visible: c.visible,
            enabled: c.enabled,
            value: c.value.clone(),
            on: c.on,
            toggles: c.toggles,
        }
    }

    /// The same for the same control in another run: numbers in a name change, its place does too.
    pub fn key(&self) -> String {
        format!("{}|{}|{}", self.kind.label(), self.id, plain(&self.name))
    }

    /// How a report names it.
    pub fn called(&self) -> String {
        called(self.kind, &self.name, &self.id)
    }
}

/// The id of a control, or nothing when it is only its window's number (Windows Forms gives
/// that for a control its program did not name): another one at every start.
fn lasting_id(id: &str) -> String {
    if id.parse::<u64>().is_ok_and(|n| n > 9_999) { String::new() } else { id.to_string() }
}

pub fn called(kind: Kind, name: &str, id: &str) -> String {
    match (name.trim().is_empty(), id.is_empty()) {
        (false, _) => format!("the {} \"{}\"", kind.label(), short(name, 60)),
        (true, false) => format!("the nameless {} #{id}", kind.label()),
        (true, true) => format!("a nameless {}", kind.label()),
    }
}

/// Lowercase, single-spaced, every run of digits one `#`: "Page 3 of 12" is "page # of #".
pub fn plain(text: &str) -> String {
    let mut out = String::new();
    for c in text.trim().chars().take(90) {
        match c {
            '0'..='9' if out.ends_with('#') => {}
            '0'..='9' => out.push('#'),
            c if c.is_whitespace() && out.ends_with(' ') => {}
            c if c.is_whitespace() => out.push(' '),
            c => out.extend(c.to_lowercase()),
        }
    }
    out
}

pub fn short(text: &str, most: usize) -> String {
    let one = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if one.chars().count() <= most { one } else { one.chars().take(most).collect::<String>() + "…" }
}

/// The class of a window without the parts made up at each start (`HwndWrapper[App;;<guid>]`,
/// `WindowsForms10.Window.8.app.0.1a2b3c_r3_ad1`).
pub fn plain_class(class: &str) -> String {
    let base = class.split('[').next().unwrap_or(class);
    plain(base.split(".app.").next().unwrap_or(base))
}

/// The program's front window, read.
#[derive(Clone, Default)]
pub struct Seen {
    pub front: Option<Win>,
    /// Every window it has, front to back.
    pub windows: Vec<Win>,
    pub things: Vec<Thing>,
    pub labels: Vec<Label>,
    /// A Windows "Save as" or "Open" window: what it lists is the user's own folder, so nothing
    /// of it but the file name and its buttons is kept.
    pub files: bool,
    /// What it shows is a web page. A page does not say which part of it scrolls.
    pub page: bool,
    live: Vec<Control>,
}

/// It shows folders of the PC, as the windows that pick a file or a folder do. Those are the
/// user's own, and "New folder" in it makes a real one: nothing in it is pressed but Cancel.
fn lists_folders(hwnd: isize) -> bool {
    use windows::Win32::Foundation::{HWND, LPARAM};
    use windows::core::BOOL;
    unsafe extern "system" fn visit(h: HWND, found: LPARAM) -> BOOL {
        let yes = is_folder_view(&crate::ground::window_class(h));
        if yes {
            unsafe { *(found.0 as *mut bool) = true };
        }
        BOOL(i32::from(!yes))
    }
    let mut found = false;
    let _ = unsafe { windows::Win32::UI::WindowsAndMessaging::EnumChildWindows(Some(HWND(hwnd as *mut _)), Some(visit), LPARAM((&raw mut found) as isize)) };
    found
}

fn is_folder_view(class: &str) -> bool {
    ["SHELLDLL_DefView", "DUIViewWndClassName", "SHBrowseForFolder ShellNameSpace Control"].contains(&class)
}

/// The id Chromium gives the page in a window.
const PAGE: &str = "RootWebArea";

/// A button that is worth two presses in a page, where nothing opens a second window: one that
/// makes a thing makes two.
fn makes_something(name: &str) -> bool {
    split_words(name).iter().any(|w| ["add", "new", "create", "save", "import", "export", "apply", "duplicate", "ok", "start", "run", "pin"].contains(&w.as_str()))
}

/// Longest list of rows that is tried: the rest of a list is more of the same.
const ROWS: usize = 3;

impl Seen {
    pub fn new(app: &App) -> Self {
        let windows = app.windows();
        let front = windows
            .iter()
            .find(|w| w.enabled && w.captioned && w.rect.w() > 60 && w.rect.h() > 40)
            .or_else(|| windows.iter().find(|w| w.enabled && w.rect.w() > 60 && w.rect.h() > 40))
            .cloned();
        let mut out = Self { windows, ..Self::default() };
        let Some(w) = &front else { return out };
        if let Some(snap) = controls::read(Read { window: Some(w.hwnd), state: true, whole: true }, &[]) {
            out.live = snap.controls;
            out.labels = snap.labels;
        }
        out.files = w.class == "#32770"
            && (out.live.iter().any(|c| c.id == "FileNameControlHost" || (c.kind == Kind::Text && c.name.to_lowercase().starts_with("file name"))) || lists_folders(w.hwnd));
        if out.files {
            out.labels.clear();
            out.live.retain(|c| match c.kind {
                Kind::Text => c.name.to_lowercase().starts_with("file name"),
                Kind::Button => ["1", "2"].contains(&c.id.as_str()),
                _ => false,
            });
        }
        // The page itself is no field to type in.
        out.page = out.live.iter().any(|c| c.id == PAGE);
        out.live.retain(|c| c.id != PAGE);
        out.things = out.live.iter().map(Thing::of).collect();
        // A control says "File" and holds the text "File": one of them is enough.
        out.labels.retain(|l| !out.things.iter().any(|t| t.name == l.text && t.rect.contains((l.rect.l + l.rect.r) / 2, (l.rect.t + l.rect.b) / 2)));
        out.front = front;
        out
    }

    pub fn title(&self) -> &str {
        self.front.as_ref().map_or("", |w| w.title.as_str())
    }

    /// A box with a message and buttons (MessageBox).
    pub fn is_message(&self) -> bool {
        self.front.as_ref().is_some_and(|w| w.class == "#32770") && !self.files && !self.things.iter().any(|t| t.kind == Kind::Text && t.enabled)
    }

    /// The name its window has in every run.
    pub fn window_key(&self) -> String {
        self.front.as_ref().map_or(String::new(), |w| format!("{}|{}", plain(&w.title), plain_class(&w.class)))
    }

    /// The controls that make it this screen: rows of a list are its contents.
    /// The rows of the lists a page makes of plain buttons, by the number of the control: which
    /// list, and which row of it. Five or more under each other, as wide as each other, half of
    /// them with a number in them (a time, a score); or five or more marks on one line, too small
    /// for a word. What they say changes with what is shown, and each is more of the same.
    pub fn rows(&self) -> BTreeMap<usize, (usize, usize)> {
        let mut lists: BTreeMap<(&str, bool, i32, i32), Vec<usize>> = BTreeMap::new();
        for (i, t) in self.things.iter().enumerate().filter(|(_, t)| self.page && matches!(t.kind, Kind::Button | Kind::Link)) {
            let (r, mark) = (t.rect, t.rect.r - t.rect.l <= 14);
            lists.entry((t.kind.label(), mark, if mark { r.t } else { r.l }, if mark { 0 } else { r.r - r.l })).or_default().push(i);
        }
        let counted = |of: &[usize]| of.iter().filter(|&&i| plain(&self.things[i].name).contains('#')).count() * 2 >= of.len();
        let lists = lists.into_iter().filter(|((_, mark, ..), of)| of.len() >= 5 && (*mark || counted(of)));
        lists.enumerate().flat_map(|(list, (_, of))| of.into_iter().enumerate().map(move |(n, i)| (i, (list, n)))).collect()
    }

    /// The controls that are left out: a list is tried by its first rows.
    pub fn more_of_the_same(&self) -> BTreeSet<usize> {
        self.rows().into_iter().filter(|(_, (_, n))| *n >= ROWS).map(|(i, _)| i).collect()
    }

    pub fn keys(&self) -> BTreeSet<String> {
        let rows = self.rows();
        let own = |i: usize, t: &Thing| !matches!(t.kind, Kind::ListItem | Kind::TreeItem) && t.visible && !rows.contains_key(&i);
        let mut out: BTreeSet<String> = self.things.iter().enumerate().filter(|(i, t)| own(*i, t)).map(|(_, t)| t.key()).collect();
        if self.is_message() {
            out.extend(self.labels.iter().map(|l| format!("says|{}", plain(&l.text))));
        }
        out
    }

    /// Nothing but its frame and an empty page.
    pub fn is_bare(&self) -> bool {
        self.labels.is_empty() && self.things.iter().zip(&self.live).all(|(t, c)| (t.kind == Kind::Text && t.value.as_deref().unwrap_or_default().is_empty()) || c.is_fitting() || c.closes_window())
    }

    /// Where a step's control is, and the live object to act on.
    pub fn find(&self, t: &Target) -> Option<(&Thing, &Control)> {
        let (name, mut found) = (plain(&t.name), Vec::new());
        for test in [
            &(|x: &Thing| x.id == t.id && x.name == t.name) as &dyn Fn(&Thing) -> bool,
            &|x: &Thing| x.id == t.id && plain(&x.name) == name,
            &|x: &Thing| !t.id.is_empty() && x.id == t.id && !matches!(t.kind, Kind::ListItem | Kind::TreeItem),
            &|x: &Thing| !name.is_empty() && plain(&x.name) == name,
        ] {
            found = self.things.iter().zip(&self.live).filter(|(x, _)| x.kind == t.kind && test(x)).collect();
            if !found.is_empty() {
                break;
            }
        }
        if found.is_empty() && t.name.is_empty() && t.id.is_empty() {
            // It had no name to know it by, and may have one now: the same box by its place.
            return self.things.iter().zip(&self.live).filter(|(x, _)| x.kind == t.kind).nth(t.nth);
        }
        found.get(t.nth).or(found.last()).copied()
    }

    pub fn target(&self, i: usize) -> Target {
        let t = &self.things[i];
        let nameless = t.id.is_empty() && t.name.is_empty();
        let nth = self.things[..i].iter().filter(|x| x.kind == t.kind && (nameless || (x.id == t.id && x.name == t.name))).count();
        Target { window: self.title().to_string(), kind: t.kind, name: t.name.clone(), id: t.id.clone(), nth }
    }

    pub fn live(&self, i: usize) -> Option<&Control> {
        self.live.get(i)
    }

    /// Everything it says and holds, by a name for each place: what two readings are compared by.
    pub fn state(&self) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        let mut put = |slot: String, value: String| {
            let n = (0..).find(|n| !out.contains_key(&format!("{slot}~{n}"))).unwrap_or(0);
            out.insert(format!("{slot}~{n}"), value);
        };
        for w in &self.windows {
            put(format!("window|{}|{}", plain_class(&w.class), plain(&w.title)), format!("{} {}", w.title, w.enabled));
        }
        for t in &self.things {
            put(t.key(), format!("{} {} {:?} {:?} {}", t.visible, t.enabled, t.on, t.value, t.name));
        }
        for l in &self.labels {
            put(label_slot(l), l.text.clone());
        }
        out
    }

    /// Its controls and texts, one a line: what a report, a judge and an agent are shown.
    pub fn tree(&self) -> String {
        let mut out = String::new();
        let mut line = |s: String| {
            if out.len() < 14_000 {
                out.push_str(&s);
                out.push('\n');
            }
        };
        for w in &self.windows {
            let front = self.front.as_ref().is_some_and(|f| f.hwnd == w.hwnd);
            line(format!("window \"{}\"{}{}", short(&w.title, 100), if front { " (in front)" } else { "" }, if w.enabled { "" } else { " (waits for the one in front)" }));
        }
        if self.files {
            line("(a Windows file window: what it lists is not shown)".into());
        }
        let mut at: Vec<(i32, i32, String)> = Vec::new();
        for t in &self.things {
            let r = t.rect;
            let mut s = format!("  {} \"{}\"", t.kind.label(), short(&t.name, 120));
            if !t.id.is_empty() {
                s.push_str(&format!(" #{}", t.id));
            }
            s.push_str(&format!(" at {},{} size {}x{}", r.l, r.t, r.w(), r.h()));
            for (yes, word) in [(!t.enabled, " disabled"), (!t.visible, " out of sight"), (t.on == Some(true), " on"), (t.toggles && t.on == Some(false), " off")] {
                if yes {
                    s.push_str(word);
                }
            }
            if let Some(v) = &t.value {
                s.push_str(&format!(" holds \"{}\"", short(v, 80)));
            }
            at.push((r.t, r.l, s));
        }
        for l in &self.labels {
            let id = if lasting_id(&l.id).is_empty() { String::new() } else { format!(" #{}", l.id) };
            at.push((l.rect.t, l.rect.l, format!("  text \"{}\"{id}", short(&l.text, 300))));
        }
        at.sort();
        at.into_iter().for_each(|(_, _, s)| line(s));
        out
    }
}

/// A text whose program names it is a place that says different things; any other is its words.
pub fn label_slot(l: &Label) -> String {
    let id = lasting_id(&l.id);
    if id.is_empty() { format!("text|{}", plain(&l.text)) } else { format!("text|#{id}") }
}

/// What differs between two readings, but for the places in `restless`, which change by
/// themselves: (place, before, after).
pub fn differs(a: &Seen, b: &Seen, restless: &HashSet<String>) -> Vec<(String, String, String)> {
    let (a, b) = (a.state(), b.state());
    let slots: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
    slots
        .into_iter()
        .filter(|s| !restless.contains(slot_of(s)) && a.get(*s) != b.get(*s))
        .map(|s| (s.clone(), a.get(s).cloned().unwrap_or_default(), b.get(s).cloned().unwrap_or_default()))
        .collect()
}

/// A place without its number among places of the same name.
pub fn slot_of(s: &str) -> &str {
    s.rsplit_once('~').map_or(s, |(a, _)| a)
}

/// Nearly all of the picture inside the frame is one colour: a program that draws with the
/// graphics card has no picture on a hidden desktop.
pub fn is_blank(img: &Image) -> bool {
    let (w, h) = (img.w as usize, img.h as usize);
    let mut counts: std::collections::HashMap<[u8; 3], usize> = std::collections::HashMap::new();
    let mut all = 0usize;
    for y in (40..h.saturating_sub(12)).step_by(2) {
        for x in (12..w.saturating_sub(12)).step_by(3) {
            let p = &img.px[(y * w + x) * 4..][..3];
            *counts.entry([p[0], p[1], p[2]]).or_default() += 1;
            all += 1;
        }
    }
    counts.values().max().is_none_or(|m| m * 1000 >= all * 998)
}

/// Why a hunt does not press what these words name on its own accord, or `None`. The words are
/// its name, its id and its tooltip.
pub fn risky(words: &str) -> Option<&'static str> {
    const WORDS: &[(&str, &[&str])] = &[
        ("it could delete something", &[
            "delete", "remove", "erase", "wipe", "uninstall", "reset", "purge", "destroy", "discard", "trash", "empty", "clear",
            "löschen", "supprimer", "eliminar", "borrar", "elimina",
        ]),
        ("it could spend money", &[
            "pay", "buy", "purchase", "order", "checkout", "donate", "subscribe", "bid", "trade", "sell", "withdraw", "deposit", "upgrade", "premium", "pro", "tip", "invest",
        ]),
        ("it could send something to others", &[
            "send", "post", "publish", "share", "submit", "tweet", "email", "mail", "call", "invite", "upload", "sync", "commit", "push", "deploy", "broadcast", "feedback",
        ]),
        ("it is about an account", &["login", "logout", "signin", "signout", "register", "account", "password", "authorize", "unlink", "pair", "unpair"]),
        ("it could change the PC", &[
            "install", "restart", "reboot", "shutdown", "hibernate", "sleep", "logoff", "administrator", "admin", "elevate", "elevated", "firewall", "driver", "flash", "firmware", "registry",
            "kill", "terminate", "autostart", "startup",
        ]),
        ("it leaves the program", &["website", "web", "browser", "github", "discord", "homepage", "online", "explorer", "print", "download", "www"]),
        ("it uses the clipboard", &["copy", "cut", "paste", "clipboard"]),
        ("it moves hardware or uses a camera or microphone", &["laser", "arm", "motor", "jog", "record", "camera", "microphone", "mic"]),
    ];
    const PHRASES: &[(&str, &[&str])] = &[
        ("it could delete something", &["format drive", "format disk", "start over"]),
        ("it could send something to others", &["report a", "contact us"]),
        ("it is about an account", &["log in", "log out", "sign in", "sign out", "sign up", "log off"]),
        ("it could change the PC", &["shut down", "update now", "check for updates", "run as", "start with windows"]),
        ("it leaves the program", &["learn more", "open in", "privacy policy", "open folder", "show in", "open url", "open link", "http"]),
    ];
    if crate::gate::requires_confirmation(words) {
        return Some("it could spend money or delete for good");
    }
    let split = split_words(words);
    for (why, list) in WORDS {
        if split.iter().any(|w| list.contains(&w.as_str())) {
            return Some(why);
        }
    }
    let all = format!(" {} ", split.join(" "));
    PHRASES.iter().find(|(_, list)| list.iter().any(|p| all.contains(&format!(" {p} ")))).map(|(why, _)| *why)
}

/// "btnDeleteAll" is "btn delete all".
fn split_words(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let (mut word, mut last_lower) = (String::new(), false);
    for c in text.chars().chain(Some(' ')) {
        let cut = !c.is_alphanumeric() || (c.is_uppercase() && last_lower);
        if cut && !word.is_empty() {
            out.push(std::mem::take(&mut word));
        }
        if c.is_alphanumeric() {
            word.extend(c.to_lowercase());
        }
        last_lower = c.is_lowercase();
    }
    out
}

/// One thing to try on a screen.
#[derive(Clone, Debug, PartialEq)]
pub struct Try {
    /// The same in every run: what has been tried is remembered by it.
    pub id: String,
    pub steps: Vec<Step>,
}

/// What goes into a text box: ordinary, then what programs forget about.
pub fn texts() -> Vec<(&'static str, String)> {
    vec![
        ("word", "abc".into()),
        ("number", "12".into()),
        ("nothing", String::new()),
        ("blanks", "   ".into()),
        ("minus", "-1".into()),
        ("huge", "99999999999999999999".into()),
        ("marks", "Zoë \"q\" 'a' <b>&amp; %s {0} \\ 😀".into()),
        ("long", "x".repeat(4_000)),
    ]
}

/// Everything there is to try on this screen, the plain things first. `held` answers why a
/// control is left alone.
pub fn tries(seen: &Seen, held: &dyn Fn(&Thing) -> bool) -> Vec<Try> {
    let mut out: Vec<Try> = Vec::new();
    let mut rows = 0;
    let listed = seen.rows();
    if seen.files {
        let cancel = Try { id: "files|cancel".into(), steps: vec![Step::File(false)] };
        // One that picks a folder has no file name.
        if !seen.things.iter().any(|t| t.kind == Kind::Text) {
            return vec![cancel];
        }
        return vec![Try { id: "files|save".into(), steps: vec![Step::File(true)] }, cancel];
    }
    let add = |out: &mut Vec<Try>, id: String, steps: Vec<Step>| {
        if !out.iter().any(|t| t.id == id) {
            out.push(Try { id, steps });
        }
    };
    let usable: Vec<(usize, &Thing)> = seen.things.iter().enumerate().filter(|(_, t)| t.enabled && !held(t)).collect();
    let buttons: Vec<(usize, &Thing)> = usable.iter().filter(|(_, t)| t.kind == Kind::Button && !t.toggles && t.visible).filter(|(i, _)| !listed.contains_key(i)).copied().collect();
    let mut later: Vec<Try> = Vec::new();
    for &(i, t) in &usable {
        let (key, to) = (t.key(), seen.target(i));
        if let Some(&(list, row)) = listed.get(&i) {
            if row < ROWS {
                add(&mut out, format!("press|row {}|list {list}", row + 1), vec![Step::Press(to)]);
            }
            continue;
        }
        match t.kind {
            Kind::Button | Kind::Link | Kind::MenuItem => {
                add(&mut out, format!("press|{key}"), vec![Step::Press(to.clone())]);
                if !seen.is_message() && t.kind != Kind::MenuItem && (!seen.page || makes_something(&t.name)) {
                    add(&mut later, format!("twice|{key}"), vec![Step::Twice(to)]);
                }
            }
            Kind::Check => {
                add(&mut out, format!("press|{key}"), vec![Step::Press(to.clone())]);
                add(&mut later, format!("back|{key}"), vec![Step::Press(to)]);
            }
            Kind::Radio | Kind::Tab if t.on != Some(true) => add(&mut out, format!("press|{key}"), vec![Step::Press(to)]),
            Kind::ListItem | Kind::TreeItem if rows < ROWS => {
                rows += 1;
                add(&mut out, format!("press|row {rows}|{}", t.id), vec![Step::Press(to)]);
            }
            Kind::Combo => {
                for n in 0..3 {
                    add(&mut out, format!("pick{n}|{key}"), vec![Step::Pick(to.clone(), n)]);
                }
            }
            Kind::Text => {
                // What takes it: the nearest buttons after the box, and the window's last one.
                let mut near = buttons.clone();
                near.sort_by_key(|(_, b)| (b.rect.t < t.rect.t - 8, (b.rect.t - t.rect.t).abs() + (b.rect.l - t.rect.r).abs()));
                // In a page that is the button of its own line; the last one is some link at its end.
                near.retain(|(_, b)| !seen.page || (b.rect.t - t.rect.t).abs() < 60);
                let mut take: Vec<usize> = near.iter().take(1).map(|b| b.0).collect();
                let last = buttons.iter().max_by_key(|(_, b)| (b.rect.t, b.rect.l)).filter(|(l, _)| !seen.page && !take.contains(l));
                take.extend(last.map(|(l, _)| *l));
                for (what, text) in texts() {
                    let typed = Step::Type(to.clone(), text);
                    add(&mut out, format!("type {what}|{key}"), vec![typed.clone()]);
                    for &b in &take {
                        add(&mut later, format!("type {what}|{key}>{}", seen.things[b].key()), vec![typed.clone(), Step::Press(seen.target(b))]);
                    }
                }
            }
            _ => {}
        }
    }
    out.append(&mut later);
    if seen.front.as_ref().is_some_and(|w| w.owned) {
        out.push(Try { id: "esc".into(), steps: vec![Step::Esc] });
    } else if !seen.is_message() {
        out.push(Try { id: "small".into(), steps: vec![Step::Small] });
    }
    out
}

/// One button after another: what the first leaves behind is where the second goes wrong. `stays`
/// are the ones known to change something and stay on this screen; each is pressed two times, so
/// that there is more than one of what it makes.
pub fn pairs(seen: &Seen, stays: &BTreeSet<String>, held: &dyn Fn(&Thing) -> bool) -> Vec<Try> {
    let all: Vec<(String, Target)> = (0..seen.things.len())
        .filter(|&i| matches!(seen.things[i].kind, Kind::Button | Kind::Link) && seen.things[i].enabled && !held(&seen.things[i]))
        .map(|i| (seen.things[i].key(), seen.target(i)))
        .collect();
    let mut out: Vec<Try> = Vec::new();
    for (a, first) in all.iter().filter(|(k, _)| stays.contains(k)) {
        for (b, then) in all.iter().filter(|(b, _)| b != a) {
            let (once, then) = (Step::Press(first.clone()), Step::Press(then.clone()));
            out.push(Try { id: format!("after {a}>{b}"), steps: vec![once.clone(), once, then] });
        }
    }
    out.truncate(40);
    out
}

/// How alike two sets of controls are, 0 to 1.
pub fn alike(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f32 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    a.intersection(b).count() as f32 / a.union(b).count() as f32
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub fn thing(kind: Kind, name: &str, at: (i32, i32)) -> Thing {
        Thing {
            kind,
            name: name.into(),
            id: String::new(),
            rect: Rect::new(at.0, at.1, at.0 + 80, at.1 + 24),
            visible: true,
            enabled: true,
            value: None,
            on: None,
            toggles: kind == Kind::Check,
        }
    }

    pub fn window(title: &str, owned: bool) -> Win {
        Win { hwnd: title.len() as isize + 1, pid: 1, title: title.into(), class: "Form".into(), rect: Rect::new(0, 0, 400, 300), enabled: true, owned, captioned: true }
    }

    pub fn screen(title: &str, things: Vec<Thing>) -> Seen {
        let w = window(title, false);
        Seen { front: Some(w.clone()), windows: vec![w], things, ..Seen::default() }
    }

    fn says(id: &str, text: &str) -> Label {
        Label { text: text.into(), id: id.into(), rect: Rect::default() }
    }

    #[test]
    fn it_does_not_press_what_deletes_pays_or_sends() {
        for name in [
            "Delete", "btnDeleteAll", "Remove item", "Pay now", "Buy", "Send", "Share…", "Sign out", "Empty recycle bin", "Report a problem", "Copy", "Install update",
            "Open website", "Log in", "Learn more", "PublishButton", "Check for updates", "🗑 Löschen", "Restart PC",
        ] {
            assert!(risky(name).is_some(), "{name}");
        }
        for name in ["Save", "Export session", "OK", "Cancel", "Settings", "Add", "Mark a lag event", "Next", "Apply", "Undo", "Display", "Play"] {
            assert!(risky(name).is_none(), "{name}: {:?}", risky(name));
        }
    }

    #[test]
    fn a_held_control_is_never_tried_not_even_after_typing() {
        let s = screen("Form", vec![thing(Kind::Text, "Name", (10, 10)), thing(Kind::Button, "Delete", (100, 10)), thing(Kind::Button, "Save", (200, 10))]);
        let all = tries(&s, &|t| risky(&t.name).is_some());
        assert!(all.iter().all(|t| !format!("{:?}", t.steps).contains("Delete")), "{all:?}");
        assert!(all.iter().any(|t| t.id.contains(">button||save")), "what is typed is saved too");
    }

    #[test]
    fn what_one_button_leaves_behind_is_tried_with_the_others() {
        let s = screen("List", vec![thing(Kind::Button, "Add", (0, 0)), thing(Kind::Button, "Sort", (100, 0)), thing(Kind::Button, "Delete", (200, 0))]);
        let all = pairs(&s, &BTreeSet::from([s.things[0].key()]), &|t| t.name == "Delete");
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].steps.iter().map(Step::words).collect::<Vec<_>>(), ["Press the button \"Add\".", "Press the button \"Add\".", "Press the button \"Sort\"."]);
    }

    #[test]
    fn a_window_that_ticks_shows_what_a_press_changed_and_nothing_else() {
        let mut a = screen("Meter", vec![thing(Kind::Button, "Mark", (0, 0))]);
        a.labels = vec![says("Latency", "37 ms"), says("Status", "Measuring")];
        let mut b = a.clone();
        b.labels[0].text = "41 ms".into();
        let restless: HashSet<String> = differs(&a, &b, &HashSet::new()).iter().map(|d| slot_of(&d.0).to_string()).collect();
        assert_eq!(restless.len(), 1);
        let mut c = b.clone();
        c.labels[0].text = "39 ms".into();
        assert!(differs(&b, &c, &restless).is_empty());
        c.labels[1].text = "Marked".into();
        assert_eq!(differs(&b, &c, &restless)[0].2, "Marked");
    }

    #[test]
    fn a_screen_is_known_by_its_controls_not_its_numbers_or_rows() {
        let a = screen("Inbox (3)", vec![thing(Kind::Button, "Page 1", (0, 0)), thing(Kind::ListItem, "Mail from Ann", (0, 40))]);
        let b = screen("Inbox (12)", vec![thing(Kind::Button, "Page 2", (0, 0)), thing(Kind::ListItem, "Mail from Bo", (0, 40))]);
        assert_eq!((a.window_key(), a.keys()), (b.window_key(), b.keys()));
        assert_eq!(plain_class("HwndWrapper[App.exe;;0fa1-22]"), "hwndwrapper");
        assert_eq!(plain_class("WindowsForms10.Window.8.app.0.141b42a_r3_ad1"), "windowsforms#.window.#");
    }

    #[test]
    fn a_windows_number_is_no_name() {
        assert_eq!((lasting_id("1312254"), lasting_id("1148"), lasting_id("SaveButton")), (String::new(), "1148".into(), "SaveButton".into()));
    }

    #[test]
    fn a_file_window_offers_two_things_and_keeps_no_names() {
        let mut s = screen("Save As", vec![thing(Kind::Button, "Save", (0, 0)), thing(Kind::Text, "File name:", (0, 40))]);
        s.files = true;
        assert_eq!(tries(&s, &|_| false).iter().map(|t| t.id.as_str()).collect::<Vec<_>>(), ["files|save", "files|cancel"]);
    }

    #[test]
    fn a_page_is_worked_through_without_what_only_windows_have() {
        let mut s = screen("App", vec![thing(Kind::Text, "Filter", (10, 10)), thing(Kind::Button, "Clear all", (100, 10)), thing(Kind::Button, "Add team", (10, 200)), thing(Kind::Button, "Border", (10, 400))]);
        let ids = |s: &Seen| tries(s, &|_| false).into_iter().map(|t| t.id).collect::<Vec<_>>();
        let twice = |all: &[String]| all.iter().filter(|i| i.starts_with("twice|")).count();
        let window = ids(&s);
        s.page = true;
        let page = ids(&s);
        assert_eq!((twice(&window), twice(&page)), (3, 1), "{page:?}");
        assert!(window.iter().any(|i| i.ends_with(">button||border")) && !page.iter().any(|i| i.ends_with(">button||border")));
        assert!(page.iter().any(|i| i.ends_with(">button||clear all")) && page.contains(&"press|button||border".to_string()));
    }

    #[test]
    fn a_list_of_buttons_in_a_page_is_tried_by_its_first_rows() {
        let view = |clock: i32, who: &str| {
            let mut all: Vec<Thing> = ["Library", "Search", "Players", "Teams", "Report", "About"].iter().enumerate().map(|(i, n)| thing(Kind::Button, n, (0, 30 * i as i32))).collect();
            all.extend((0..12).map(|i| thing(Kind::Button, &format!("{clock}:{i} {who} {}", ["wall", "hatch", "camera"][i % 3]), (400, 30 * i as i32))));
            all.extend((0..6).map(|i| {
                let mut mark = thing(Kind::Button, &format!("{who} mark {}", ["a", "b", "c", "d", "e", "f"][i]), (100 + 20 * i as i32, 700));
                mark.rect.r = mark.rect.l + 10;
                mark
            }));
            Seen { page: true, ..screen("App", all) }
        };
        let (a, b) = (view(2, "Ann"), view(1, "Bob"));
        assert_eq!((a.keys(), a.keys().len()), (b.keys(), 6), "another round is the same screen");
        let ids = |s: &Seen| tries(s, &|_| false).into_iter().map(|t| t.id).filter(|i| i.starts_with("press|")).collect::<Vec<_>>();
        assert_eq!((ids(&a), ids(&a).len()), (ids(&b), 12), "{:?}", ids(&a));
        assert_eq!(a.more_of_the_same().len(), 12);
        // A window tells its lists apart itself.
        assert!(Seen { page: false, ..a }.rows().is_empty());
    }

    #[test]
    fn a_window_that_picks_a_folder_is_only_cancelled() {
        let mut s = screen("Select Folder", vec![thing(Kind::Button, "Select Folder", (0, 0))]);
        s.files = true;
        assert_eq!(tries(&s, &|_| false).iter().map(|t| t.id.as_str()).collect::<Vec<_>>(), ["files|cancel"]);
        assert!(is_folder_view("SHELLDLL_DefView") && !is_folder_view("SysListView32"), "a list of the program's own is its own");
    }

    #[test]
    fn one_colour_under_the_title_is_no_picture() {
        let mut img = Image::new(100, 100);
        assert!(is_blank(&img));
        img.fill(Rect::new(0, 0, 100, 30), [240, 240, 240]);
        img.fill(Rect::new(3, 30, 97, 97), [255, 255, 255]);
        assert!(is_blank(&img), "a white page in a black frame");
        img.fill(Rect::new(10, 50, 60, 90), [200, 10, 10]);
        assert!(!is_blank(&img));
    }
}

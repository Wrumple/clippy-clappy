//! What counts as a bug without anybody's opinion: rules over what was done and what the program
//! showed before and after it. Each one says what was to be expected and what was seen.

use super::app::Crash;
use super::see::{Seen, Thing, differs, plain, plain_class, short};
use super::step::{Expect, Step};
use crate::controls::Kind;
use std::collections::HashSet;

/// What the rules can come upon. The order is how bad it is, the worst first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Rule {
    Crash,
    Hang,
    NoRestart,
    Exception,
    NotSaved,
    TwoWindows,
    LostInput,
    Forgotten,
    Unmet,
    Dead,
    OutOfReach,
    Overlap,
    RawText,
    NoEsc,
    Nameless,
}

impl Rule {
    pub const ALL: [Rule; 15] = [
        Rule::Crash,
        Rule::Hang,
        Rule::NoRestart,
        Rule::Exception,
        Rule::NotSaved,
        Rule::TwoWindows,
        Rule::LostInput,
        Rule::Forgotten,
        Rule::Unmet,
        Rule::Dead,
        Rule::OutOfReach,
        Rule::Overlap,
        Rule::RawText,
        Rule::NoEsc,
        Rule::Nameless,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Rule::Crash => "crash",
            Rule::Hang => "hang",
            Rule::NoRestart => "does not start again",
            Rule::Exception => "error from inside",
            Rule::NotSaved => "nothing saved",
            Rule::TwoWindows => "opens twice",
            Rule::LostInput => "input lost",
            Rule::Forgotten => "setting forgotten",
            Rule::Unmet => "does not do what it says",
            Rule::Dead => "dead control",
            Rule::OutOfReach => "out of reach",
            Rule::Overlap => "controls overlap",
            Rule::RawText => "raw text",
            Rule::NoEsc => "Esc does nothing",
            Rule::Nameless => "nameless control",
        }
    }

    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|r| r.name() == name)
    }

    /// Whether it is a bug at all can depend on what the program is for: somebody who has read
    /// what it is about looks at it before an agent is sent. The rest speak for themselves.
    pub fn needs_a_look(self) -> bool {
        !matches!(self, Rule::Crash | Rule::Hang | Rule::NoRestart | Rule::Exception | Rule::NotSaved | Rule::TwoWindows)
    }
}

/// Something a rule came upon.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub rule: Rule,
    /// The place it is about: with the rule, what makes two finds the same bug.
    pub about: String,
    pub title: String,
    pub expected: String,
    pub seen: String,
}

impl Found {
    pub fn key(&self) -> String {
        format!("{}|{}", self.rule.name(), self.about)
    }
}

/// How a step ended.
pub enum After {
    Seen(Box<Seen>),
    Crashed(Crash),
    /// No answer from its window for this many seconds.
    Hung(u64),
    /// It ended as programs do (its Exit was pressed).
    Ended,
    /// The step could not be done, and why.
    Missing(String),
}

/// The first line of a trace that names a place in the program, for telling crashes apart.
fn crash_place(c: &Crash) -> String {
    let line = c.trace.lines().map(str::trim).find(|l| l.starts_with("at ") || l.contains("panicked at") || l.contains("Exception Info") || (l.contains("Error:") && !l.contains(' ')));
    line.map_or_else(|| format!("exit code {}", c.code), plain)
}

pub fn crash(step: &Step, c: &Crash) -> Found {
    let said = c.trace.lines().map(str::trim).find(|l| l.contains("Exception") || l.contains("panicked") || l.contains("Error")).unwrap_or_default();
    Found {
        rule: Rule::Crash,
        about: crash_place(c),
        title: format!("It crashes: {}", step.words().trim_end_matches('.')),
        expected: "The program keeps running.".into(),
        seen: format!("The program ended with exit code {} (0x{:08X}). {}", c.code, c.code as u32, short(said, 300)).trim().to_string(),
    }
}

pub fn hang(step: &Step, seconds: u64) -> Found {
    Found {
        rule: Rule::Hang,
        about: step.target().map_or_else(|| step.words(), |t| plain(&t.called())),
        title: format!("It hangs: {}", step.words().trim_end_matches('.')),
        expected: "Its window keeps answering.".into(),
        seen: format!("Its window answered nothing for {seconds} seconds."),
    }
}

/// Words that only a program's inside says. `typed` is what the hunt itself put in.
pub fn inside_words(text: &str, typed: &[String]) -> Option<(Rule, String)> {
    if typed.iter().any(|t| !t.trim().is_empty() && text.contains(t.trim())) {
        return None;
    }
    const ERRORS: [&str; 12] = [
        "Object reference not set",
        "Unhandled exception",
        "unhandled exception",
        "Traceback (most recent call last)",
        "panicked at",
        "NullReferenceException",
        "ArgumentException",
        "InvalidOperationException",
        "Stack trace",
        "stack trace:",
        "Uncaught TypeError",
        "Cannot read properties of",
    ];
    const RAW: [&str; 9] = ["[object Object]", "System.Collections.", "System.Windows.", "undefined", "NaN", "{0}", "{1}", "%s", "%d"];
    let word = |w: &str| {
        text.match_indices(w).any(|(at, _)| {
            let side = |c: Option<char>| !c.is_some_and(|c| c.is_alphanumeric());
            !w.chars().all(char::is_alphanumeric) || (side(text[..at].chars().next_back()) && side(text[at + w.len()..].chars().next()))
        })
    };
    if let Some(w) = ERRORS.iter().find(|w| text.contains(**w)) {
        return Some((Rule::Exception, (*w).to_string()));
    }
    // "undefined" in a sentence can be meant; alone, or as a value in a line, it is a slip.
    RAW.iter().find(|w| word(w) && (**w != "undefined" || text.split_whitespace().count() <= 4)).map(|w| (Rule::RawText, (*w).to_string()))
}

/// Rules over one reading, whatever led to it.
pub fn standing(seen: &Seen, typed: &[String]) -> Vec<Found> {
    let mut out = Vec::new();
    if seen.files {
        return out;
    }
    let screen = seen.window_key();
    let texts = seen.labels.iter().map(|l| &l.text).chain(seen.things.iter().filter(|t| !matches!(t.kind, Kind::Text)).map(|t| &t.name));
    for text in texts {
        if let Some((rule, word)) = inside_words(text, typed) {
            out.push(Found {
                rule,
                about: format!("{screen}|{}", if rule == Rule::Exception { word.clone() } else { plain(text) }),
                title: format!("\"{}\" shows \"{word}\"", short(seen.title(), 40)),
                expected: "Words for the person using it.".into(),
                seen: format!("The window \"{}\" says \"{}\".", seen.title(), short(text, 300)),
            });
        }
    }
    let pressable = |t: &&Thing| t.visible && t.enabled && matches!(t.kind, Kind::Button | Kind::Check | Kind::Radio | Kind::Text | Kind::Combo | Kind::Link);
    let all: Vec<&Thing> = seen.things.iter().filter(pressable).collect();
    for (i, a) in all.iter().enumerate() {
        for b in &all[i + 1..] {
            let both = a.rect.intersect(&b.rect);
            let area = |r: &crate::capture::Rect| i64::from(r.w()) * i64::from(r.h());
            let within = both == a.rect || both == b.rect;
            if !within && !both.empty() && area(&both) * 4 > area(&a.rect).min(area(&b.rect)) {
                let mut names = [a.called(), b.called()];
                names.sort();
                out.push(Found {
                    rule: Rule::Overlap,
                    about: format!("{screen}|{}|{}", a.key(), b.key()),
                    title: format!("{} and {} lie over each other", names[0], names[1]),
                    expected: "Each control has its own place.".into(),
                    seen: format!("In \"{}\" they share {} x {} pixels.", seen.title(), both.w(), both.h()),
                });
            }
        }
    }
    out
}

/// Controls nobody gave a name (a screen reader says "button"), and controls a person can't get
/// to: outside the window with nothing to scroll. These ask the live controls, so they are apart.
pub fn standing_live(seen: &Seen) -> Vec<Found> {
    let mut out = Vec::new();
    let Some(front) = seen.front.as_ref().filter(|_| !seen.files && !seen.is_message()) else { return out };
    let screen = seen.window_key();
    let mut nameless: Vec<String> = Vec::new();
    for (i, t) in seen.things.iter().enumerate() {
        let Some(c) = seen.live(i) else { continue };
        let usable = t.enabled && matches!(t.kind, Kind::Button | Kind::Check | Kind::Radio | Kind::Text | Kind::Combo);
        if !usable || t.rect.empty() {
            continue;
        }
        if t.name.is_empty() && t.visible && !c.is_fitting() && (t.kind != Kind::Text || c.editable()) {
            nameless.push(format!("{} at {},{}", t.called(), t.rect.l - front.rect.l, t.rect.t - front.rect.t));
        }
        let (x, y) = ((t.rect.l + t.rect.r) / 2, (t.rect.t + t.rect.b) / 2);
        if !seen.page && !t.name.is_empty() && !front.rect.contains(x, y) && !c.is_fitting() && !c.can_be_scrolled_to() {
            out.push(Found {
                rule: Rule::OutOfReach,
                about: format!("{screen}|{}", t.key()),
                title: format!("{} can't be reached in \"{}\"", t.called(), short(seen.title(), 40)),
                expected: "Every control can be seen, or scrolled to.".into(),
                seen: format!(
                    "The window is {} x {} pixels and the control lies at {},{} in it; nothing there scrolls.",
                    front.rect.w(),
                    front.rect.h(),
                    t.rect.l - front.rect.l,
                    t.rect.t - front.rect.t
                ),
            });
        }
    }
    if !nameless.is_empty() {
        out.push(Found {
            rule: Rule::Nameless,
            about: screen,
            title: format!("{} control{} in \"{}\" without a name", nameless.len(), if nameless.len() == 1 { "" } else { "s" }, short(seen.title(), 40)),
            expected: "Every control has an accessible name, so a screen reader can say what it is.".into(),
            seen: format!("No name: {}.", nameless.join("; ")),
        });
    }
    out
}

/// What a step did beside what the windows show.
#[derive(Clone, Copy, Debug, Default)]
pub struct Beside {
    /// The window's picture is another one, and it stands still when nothing is done.
    pub picture: bool,
    /// Files in its folder came, went or grew.
    pub files: bool,
    /// It started another program.
    pub started: bool,
    /// A file to save to was named, and nothing came to be there.
    pub unsaved: bool,
}

/// Rules over a step: `before` and `after` it.
pub fn moved(step: &Step, before: &Seen, after: &Seen, beside: Beside, restless: &HashSet<String>) -> Vec<Found> {
    let mut out = Vec::new();
    let changed = differs(before, after, restless);
    match step {
        Step::Press(t) => {
            let was = before.find(t).map(|(x, _)| x.clone()).or_else(|| before.things.iter().find(|x| x.kind == t.kind && x.name == t.name && x.id == t.id).cloned());
            let now = after.things.iter().find(|x| x.kind == t.kind && x.id == t.id && x.name == t.name);
            let same_window = before.window_key() == after.window_key();
            if t.kind == Kind::Check
                && same_window
                && let (Some(a), Some(b)) = (was.as_ref().and_then(|x| x.on), now.and_then(|x| x.on))
                && a == b
                && changed.is_empty()
            {
                out.push(Found {
                    rule: Rule::LostInput,
                    about: format!("{}|{}", before.window_key(), was.as_ref().map(Thing::key).unwrap_or_default()),
                    title: format!("{} does not change when it is clicked", t.called()),
                    expected: format!("It turns {}.", if a { "off" } else { "on" }),
                    seen: format!("It stays {}, and nothing else changes.", if a { "on" } else { "off" }),
                });
            }
            let acts = matches!(t.kind, Kind::Button | Kind::Link | Kind::MenuItem);
            // A page shows most of what a button did by a colour, which is not read here.
            if acts && !before.page && changed.is_empty() && !beside.picture && !beside.files && !beside.started {
                out.push(Found {
                    rule: Rule::Dead,
                    about: format!("{}|{}", before.window_key(), was.as_ref().map(Thing::key).unwrap_or_else(|| plain(&t.called()))),
                    title: format!("{} does nothing", t.called()),
                    expected: "Something happens, or it is greyed out, or it says why not.".into(),
                    seen: "No text, control, window or file changed after it was pressed.".into(),
                });
            }
        }
        Step::Twice(t) => {
            for w in after.windows.iter().filter(|w| w.captioned) {
                let same = |all: &Seen| all.windows.iter().filter(|x| x.captioned && x.title == w.title && plain_class(&x.class) == plain_class(&w.class) && x.rect.w() == w.rect.w()).count();
                if same(after) >= 2 && same(before) == 0 {
                    out.push(Found {
                        rule: Rule::TwoWindows,
                        about: format!("{}|{}", before.window_key(), plain(&t.called())),
                        title: format!("Double-clicking {} opens \"{}\" twice", t.called(), short(&w.title, 40)),
                        expected: "One window.".into(),
                        seen: format!("{} windows \"{}\", one over the other.", same(after), w.title),
                    });
                    break;
                }
            }
        }
        Step::Esc => {
            let still = before.front.as_ref().is_some_and(|b| after.windows.iter().any(|w| w.hwnd == b.hwnd));
            if still && changed.is_empty() && !before.is_message() {
                out.push(Found {
                    rule: Rule::NoEsc,
                    about: before.window_key(),
                    title: format!("Esc does not close \"{}\"", short(before.title(), 40)),
                    expected: "Esc closes a dialog, as it does everywhere in Windows.".into(),
                    seen: "The dialog stays open and nothing changes.".into(),
                });
            }
        }
        Step::File(true) if beside.unsaved => out.push(Found {
            rule: Rule::NotSaved,
            about: before.window_key(),
            title: "Save closes the window and saves nothing".into(),
            expected: "The file is there, with something in it.".into(),
            seen: "The window closed and there is no such file, or an empty one.".into(),
        }),
        _ => {}
    }
    out
}

/// A box refuses even plain words and numbers.
pub fn takes_nothing(step: &Step, before: &Seen) -> Option<Found> {
    let t = step.target()?;
    Some(Found {
        rule: Rule::LostInput,
        about: format!("{}|{}", before.window_key(), plain(&t.called())),
        title: format!("{} does not take what is put in it", t.called()),
        expected: "It holds what was typed, or is greyed out.".into(),
        seen: "It is enabled and says it can be edited, and holds something else afterwards, for a word and for a number.".into(),
    })
}

/// What was to be so and is not. `None`: it is.
pub fn unmet(e: &Expect, seen: &Seen) -> Option<Found> {
    let says = |s: &str| {
        let want = s.to_lowercase();
        let mut all = seen.labels.iter().map(|l| &l.text).chain(seen.things.iter().map(|t| &t.name)).chain(seen.things.iter().filter_map(|t| t.value.as_ref()));
        all.any(|t| t.to_lowercase().contains(&want))
    };
    let open = |s: &str| seen.windows.iter().any(|w| w.title.to_lowercase().contains(&s.to_lowercase()));
    let titles = || seen.windows.iter().map(|w| format!("\"{}\"", w.title)).collect::<Vec<_>>().join(", ");
    let (ok, was) = match e {
        Expect::Text(s) => (says(s), format!("No text in \"{}\" says it.", seen.title())),
        Expect::NoText(s) => (!says(s), format!("\"{}\" still says it.", seen.title())),
        Expect::Window(s) => (open(s), format!("The open windows: {}.", titles())),
        Expect::NoWindow(s) => (!open(s), format!("The open windows: {}.", titles())),
        Expect::Holds(t, want) | Expect::Kept(t, want) => {
            let now = seen.find(t).map(|(x, _)| x.clone()).or_else(|| seen.things.iter().find(|x| x.kind == t.kind && x.id == t.id && x.name == t.name).cloned());
            let holds = now.as_ref().map(held);
            (holds.as_deref().is_some_and(|h| h.trim() == want.trim()), format!("It holds \"{}\".", short(holds.as_deref().unwrap_or("(it is not there)"), 200)))
        }
    };
    let what = Step::Expect(e.clone()).words();
    (!ok).then(|| Found {
        rule: if matches!(e, Expect::Kept(..)) { Rule::Forgotten } else { Rule::Unmet },
        about: plain(&what),
        title: format!("Not so: {}", what.trim_end_matches('.')),
        expected: what,
        seen: was,
    })
}

/// What a control holds, as one text: on or off, or its words.
pub fn held(t: &Thing) -> String {
    match (t.on, &t.value) {
        (Some(on), _) if t.toggles || matches!(t.kind, Kind::Check | Kind::Radio) => if on { "on" } else { "off" }.into(),
        (_, v) => v.clone().unwrap_or_default(),
    }
}

/// After a restart: a setting that is back to what it was, while another on the same screen was
/// kept. A screen that keeps nothing never said it would.
pub fn forgotten(screen: &str, set: &[(super::step::Target, String, String)], now: &Seen) -> Vec<(super::step::Target, String, Found)> {
    let holds = |t: &super::step::Target| now.things.iter().find(|x| x.kind == t.kind && x.id == t.id && plain(&x.name) == plain(&t.name)).map(held);
    let kept = set.iter().filter(|(t, _, new)| holds(t).is_some_and(|h| h == *new)).count();
    if kept == 0 {
        return Vec::new();
    }
    set.iter()
        .filter_map(|(t, old, new)| {
            let h = holds(t)?;
            (h != *new && h == *old).then(|| {
                let found = Found {
                    rule: Rule::Forgotten,
                    about: format!("{screen}|{}", plain(&t.called())),
                    title: format!("{} is forgotten when the program is closed", t.called()),
                    expected: format!("It still holds \"{}\", as {kept} other setting{} there {} kept.", short(new, 60), if kept == 1 { "" } else { "s" }, if kept == 1 { "is" } else { "are" }),
                    seen: format!("It is back to \"{}\".", short(old, 60)),
                };
                (t.clone(), new.clone(), found)
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::see::tests::{screen, thing, window};
    use super::super::step::Target;
    use super::*;
    use crate::controls::Label;

    fn on(s: &Seen, i: usize) -> Target {
        s.target(i)
    }

    fn rules(f: &[Found]) -> Vec<Rule> {
        f.iter().map(|f| f.rule).collect()
    }

    #[test]
    fn a_button_is_dead_only_when_nothing_at_all_came_of_it() {
        let s = screen("App", vec![thing(Kind::Button, "Refresh", (0, 0))]);
        let step = Step::Press(on(&s, 0));
        assert_eq!(rules(&moved(&step, &s, &s, Beside::default(), &HashSet::new())), [Rule::Dead]);
        for b in [Beside { picture: true, ..Default::default() }, Beside { files: true, ..Default::default() }, Beside { started: true, ..Default::default() }] {
            assert!(moved(&step, &s, &s, b, &HashSet::new()).is_empty(), "{b:?}");
        }
        let mut said = s.clone();
        said.labels.push(Label { text: "Done".into(), id: String::new(), rect: Default::default() });
        assert!(moved(&step, &s, &said, Beside::default(), &HashSet::new()).is_empty());
    }

    #[test]
    fn a_box_that_keeps_its_state_is_input_lost() {
        let mut s = screen("App", vec![thing(Kind::Check, "Dark mode", (0, 0))]);
        s.things[0].on = Some(false);
        let step = Step::Press(on(&s, 0));
        assert_eq!(rules(&moved(&step, &s, &s, Beside::default(), &HashSet::new())), [Rule::LostInput]);
        let mut now = s.clone();
        now.things[0].on = Some(true);
        assert!(moved(&step, &s, &now, Beside::default(), &HashSet::new()).is_empty());
    }

    #[test]
    fn two_of_the_same_window_after_a_double_click() {
        let s = screen("App", vec![thing(Kind::Button, "Limits", (0, 0))]);
        let step = Step::Twice(on(&s, 0));
        let mut one = s.clone();
        one.windows.push(window("Limits", true));
        assert!(moved(&step, &s, &one, Beside::default(), &HashSet::new()).is_empty());
        let mut two = one.clone();
        two.windows.push(window("Limits", true));
        assert_eq!(rules(&moved(&step, &s, &two, Beside::default(), &HashSet::new())), [Rule::TwoWindows]);
        // WPF makes up a class for every window it opens.
        two.windows[1].class = "HwndWrapper[App.exe;;0b1c7a1e-6c1f-4c52-9d3a-1f0e2d3c4b5a]".into();
        two.windows[2].class = "HwndWrapper[App.exe;;f7e6d5c4-b3a2-4190-8f7e-6d5c4b3a2910]".into();
        assert_eq!(rules(&moved(&step, &s, &two, Beside::default(), &HashSet::new())), [Rule::TwoWindows]);
    }

    #[test]
    fn words_from_the_inside() {
        let none: [String; 0] = [];
        assert_eq!(inside_words("Object reference not set to an instance of an object.", &none).map(|x| x.0), Some(Rule::Exception));
        assert_eq!(inside_words("Average: NaN ms", &none).map(|x| x.0), Some(Rule::RawText));
        assert_eq!(inside_words("Hello {0}", &none).map(|x| x.0), Some(Rule::RawText));
        for fine in ["Nancy", "Enter a whole number", "The key is undefined in this document and will be made", "100%"] {
            assert_eq!(inside_words(fine, &none), None, "{fine}");
        }
        assert_eq!(inside_words("Saved as %s {0}", &["%s {0}".into()]), None, "the hunt typed that itself");
    }

    #[test]
    fn esc_has_to_close_a_dialog_but_not_a_question() {
        let mut s = screen("Limits", vec![thing(Kind::Button, "Apply", (0, 0)), thing(Kind::Text, "Rate", (0, 40))]);
        assert_eq!(rules(&moved(&Step::Esc, &s, &s, Beside::default(), &HashSet::new())), [Rule::NoEsc]);
        let mut gone = s.clone();
        gone.windows.clear();
        assert!(moved(&Step::Esc, &s, &gone, Beside::default(), &HashSet::new()).is_empty());
        s.things.pop();
        s.front.as_mut().unwrap().class = "#32770".into();
        assert!(moved(&Step::Esc, &s, &s, Beside::default(), &HashSet::new()).is_empty(), "Yes or No has to be answered");
    }

    #[test]
    fn a_setting_is_forgotten_only_beside_one_that_is_kept() {
        let mut s = screen("Settings", vec![thing(Kind::Check, "Sound", (0, 0)), thing(Kind::Check, "Dark", (0, 30))]);
        s.things[0].on = Some(true);
        s.things[1].on = Some(false);
        let set = vec![(on(&s, 0), "off".to_string(), "on".to_string()), (on(&s, 1), "off".to_string(), "on".to_string())];
        let out = forgotten("settings", &set, &s);
        assert_eq!(out.iter().map(|x| x.0.name.as_str()).collect::<Vec<_>>(), ["Dark"]);
        s.things[0].on = Some(false);
        assert!(forgotten("settings", &set, &s).is_empty(), "it keeps nothing, and never said so");
    }

    #[test]
    fn controls_over_each_other_are_seen_and_one_inside_another_is_fine() {
        let s = screen("App", vec![thing(Kind::Button, "A", (0, 0)), thing(Kind::Button, "B", (30, 4))]);
        assert_eq!(rules(&standing(&s, &[])), [Rule::Overlap]);
        let mut s = screen("App", vec![thing(Kind::Text, "Search", (0, 0)), thing(Kind::Button, "X", (50, 0))]);
        s.things[1].rect.r = 78;
        assert!(standing(&s, &[]).is_empty());
    }

    #[test]
    fn a_promise_is_checked_against_what_is_there() {
        let mut s = screen("App", vec![thing(Kind::Text, "Name", (0, 0))]);
        s.things[0].value = Some("Bob".into());
        assert_eq!(unmet(&Expect::Holds(on(&s, 0), "Bob".into()), &s), None);
        assert_eq!(unmet(&Expect::Holds(on(&s, 0), "Al".into()), &s).map(|f| f.rule), Some(Rule::Unmet));
        assert_eq!(unmet(&Expect::Window("app".into()), &s), None);
        assert!(unmet(&Expect::Text("Saved".into()), &s).is_some());
    }

    #[test]
    fn the_same_crash_from_two_buttons_is_one_bug() {
        let c = |code| Crash { code, trace: "Unhandled: System.FormatException\n   at App.Form1.Parse(String s)\n   at X".into() };
        let press = |n: &str| Step::Press(Target { window: "A".into(), kind: Kind::Button, name: n.into(), id: String::new(), nth: 0 });
        assert_eq!(crash(&press("A"), &c(5)).key(), crash(&press("B"), &c(5)).key());
        assert_ne!(crash(&press("A"), &c(5)).key(), crash(&press("A"), &Crash { code: 5, trace: String::new() }).key());
    }

    #[test]
    fn rules_are_kept_by_name() {
        assert!(Rule::ALL.iter().all(|r| Rule::named(r.name()) == Some(*r)));
    }
}

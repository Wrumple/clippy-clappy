//! Commands about the window in front, settled against its real controls instead of a
//! screenshot: "type alice in the name field", "check remember me", "set color to green",
//! "open the file menu and click print", "fill in name with Bob and city with Oslo".
//!
//! A command only counts when the control it names exists (asked of UI Automation through
//! [`Ui`]); anything else is left to the older reflexes and the vision model. That is what
//! makes the loose grammar safe: "check my email" is not a check box, so it is not ours.
//!
//! One step is parsed and run at a time, because the next one may name a control that does
//! not exist yet (a menu item before its menu is open).

use crate::actions::{self, Action, ActionHooks};
use crate::capture::Rect;
use crate::config::Speed;
use crate::controls::{self, Control, Kind, Role, Snapshot};
use crate::reflex;
use crate::takeover::TakeoverHandle;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verb {
    Type,
    Fill,
    Set,
    Clear,
    Check(Option<bool>),
    Choose,
    Click,
    Keys,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    /// `field: None` = where the keyboard is, or the window's one editor.
    TypeInto { text: String, field: Option<String>, replace: bool },
    Clear { field: Option<String> },
    /// `on: None` = flip it.
    Check { name: String, on: Option<bool> },
    Choose { item: String, from: Option<String> },
    Click { name: String },
    /// Keys and other plain reflex actions inside a chain ("... and press enter").
    Batch { actions: Vec<Action>, summary: String },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hit {
    Exact,
    Close,
    No,
}

/// What the parser may ask about the window in front.
pub trait Ui {
    fn find(&self, name: &str, role: Role) -> Hit;
    /// The window itself goes by this name ("notepad" for a Notepad window).
    fn is_window(&self, name: &str) -> bool;
    /// A drop-down is on screen (its options stay unlisted until it is opened).
    fn has_dropdowns(&self) -> bool;
}

impl Ui for Snapshot {
    fn find(&self, name: &str, role: Role) -> Hit {
        match self.best(name, role) {
            Some((_, 100)) => Hit::Exact,
            Some(_) => Hit::Close,
            None => Hit::No,
        }
    }

    fn is_window(&self, name: &str) -> bool {
        let n = name.trim().to_ascii_lowercase();
        n.len() >= 3
            && (self.title.to_ascii_lowercase().contains(&n)
                || self.process.to_ascii_lowercase().trim_end_matches(".exe") == n)
    }

    fn has_dropdowns(&self) -> bool {
        self.controls.iter().any(|c| c.kind == Kind::Combo && c.visible && c.enabled)
    }
}

/// The same text twice: as written (for what gets typed) and lowercased (for matching).
/// ASCII lowercasing keeps every byte offset, so one index cuts both.
#[derive(Clone, Copy)]
struct P<'a> {
    o: &'a str,
    l: &'a str,
}

impl<'a> P<'a> {
    fn cut(self, from: usize, to: usize) -> Self {
        P { o: &self.o[from..to], l: &self.l[from..to] }
    }

    fn trim(self) -> Self {
        let end = self.l.trim_end().len();
        let start = (self.l.len() - self.l.trim_start().len()).min(end);
        self.cut(start, end)
    }

    fn after(self, prefix: &str) -> Option<Self> {
        self.l.starts_with(prefix).then(|| self.cut(prefix.len(), self.l.len()))
    }

    fn before(self, suffix: &str) -> Option<Self> {
        self.l.ends_with(suffix).then(|| self.cut(0, self.l.len() - suffix.len()))
    }

    fn is_empty(self) -> bool {
        self.l.trim().is_empty()
    }
}

/// (verb, leans towards replacing what the field holds)
const TYPE_VERBS: &[(&str, bool)] = &[
    ("type in ", false),
    ("type ", false),
    ("enter ", true),
    ("write ", false),
    ("input ", true),
    ("put ", true),
    ("insert ", false),
    ("add ", false),
];
const TEXT_INTROS: &[&str] = &[
    "the words ", "the word ", "the text ", "the phrase ", "the following ", "the value ",
    "the number ",
];
const LOCS: &[&str] = &[" into ", " in to ", " inside ", " in ", " on "];
const FIELD_WORDS: &[&str] = &[
    " text field", " text box", " textbox", " text area", " input field", " input box", " field",
    " box", " input", " bar", " area", " editor", " entry",
];
const CHECK_WORDS: &[&str] = &[
    " check box", " checkbox", " box", " option", " switch", " toggle", " setting",
];
const CONTAINER_WORDS: &[&str] = &[
    " drop-down list", " dropdown list", " drop down list", " dropdown menu", " dropdown",
    " drop-down", " drop down", " combo box", " combobox", " combo", " list", " menu", " box",
    " group", " section", " selector", " options", " setting",
];
const ITEM_WORDS: &[&str] = &[" radio button", " option", " item", " entry", " button", " tab"];
const CLICK_WORDS: &[&str] = &[
    " menu item", " button", " tab", " link", " menu", " icon", " item", " option", " entry",
    " dropdown", " drop-down", " section", " field", " box",
];
const CLEAR_VERBS: &[&str] = &[
    "clear out ", "clear ", "empty ", "erase ", "wipe ", "delete everything in ",
    "delete all the text in ", "delete all text in ", "delete the text in ",
];
const SEPS: &[&str] = &[" and then ", ", then ", " then ", "; ", " and ", ", "];
const ENTER_TAILS: &[&str] = &[
    " and then press enter", " and press enter", " then press enter", " and hit enter",
    " then hit enter", ", press enter",
];

fn strip_article(mut p: P<'_>) -> P<'_> {
    loop {
        p = p.trim();
        let Some(next) = ["the ", "my ", "this ", "that ", "a ", "an "].iter().find_map(|a| p.after(a))
        else {
            return p;
        };
        p = next;
    }
}

fn strip_words<'a>(p: P<'a>, words: &[&'static str]) -> (P<'a>, Option<&'static str>) {
    let p = p.trim();
    for w in words {
        if let Some(rest) = p.before(w)
            && !rest.is_empty()
        {
            return (rest.trim(), Some(w));
        }
    }
    (p, None)
}

fn unquote(s: &str) -> &str {
    let t = s.trim();
    for (open, close) in [('"', '"'), ('\'', '\''), ('\u{201c}', '\u{201d}'), ('\u{2018}', '\u{2019}')] {
        if t.len() >= open.len_utf8() + close.len_utf8()
            && t.starts_with(open)
            && t.ends_with(close)
        {
            return &t[open.len_utf8()..t.len() - close.len_utf8()];
        }
    }
    t
}

/// Text in quotes at the start, and what follows the closing quote.
fn quoted(p: P<'_>) -> Option<(&str, P<'_>)> {
    let p = p.trim();
    let open = p.o.chars().next()?;
    let close = match open {
        '"' => '"',
        '\'' => '\'',
        '\u{201c}' => '\u{201d}',
        '\u{2018}' => '\u{2019}',
        _ => return None,
    };
    let end = p.o.rfind(close)?;
    if end < open.len_utf8() {
        return None;
    }
    Some((&p.o[open.len_utf8()..end], p.cut(end + close.len_utf8(), p.o.len())))
}

/// A named text control of the window: `the name field`, `notes`, `the search box`.
fn text_field(p: P<'_>, ui: &dyn Ui) -> Option<String> {
    let (name, suffix) = strip_words(strip_article(p), FIELD_WORDS);
    let name = strip_article(name);
    if name.is_empty() {
        return None;
    }
    match ui.find(name.l, Role::Text) {
        Hit::Exact => Some(name.l.to_string()),
        // "in the city" is more likely part of the sentence than a field called "City center".
        Hit::Close if suffix.is_some() => Some(name.l.to_string()),
        _ => None,
    }
}

/// "here", "this window", "the notepad window", "it": the place the keyboard already is.
fn is_here(p: P<'_>, ui: &dyn Ui) -> bool {
    let t = strip_article(p).l;
    matches!(
        t,
        "" | "here" | "window" | "app" | "page" | "document" | "it" | "box" | "field"
            | "text box" | "text field" | "editor"
    ) || [" window", " app", " page", " document"].iter().any(|w| t.ends_with(w))
        || ui.is_window(t)
}

/// The text a typing verb is given, as written. `strict` asks for proof that it is literal
/// (quotes, or "the words ..."): "write a poem" is a request, not eleven characters.
fn literal(body: P<'_>, verb: &str, strict: bool) -> Option<String> {
    let body = body.trim();
    let (body, intro) = match TEXT_INTROS.iter().find_map(|i| body.after(i)) {
        Some(rest) => (rest.trim(), true),
        None => (body, false),
    };
    if let Some((text, tail)) = quoted(body) {
        return (tail.is_empty() && !text.is_empty()).then(|| text.to_string());
    }
    if body.is_empty() || (strict && !intro) {
        return None;
    }
    let asks_for_writing = ["a ", "an ", "me ", "some ", "something", "up ", "down "]
        .iter()
        .any(|w| body.l.starts_with(w));
    if verb.starts_with("write") && asks_for_writing && !intro {
        return None;
    }
    Some(body.o.to_string())
}

/// `<verb> <text> in|into <field>`: the last "in" whose right side is a real text control.
fn type_clause(body: P<'_>, verb: &str, lean_replace: bool, ui: &dyn Ui) -> Option<Step> {
    let body = body.trim();
    let step = |text: String, field: String| Step::TypeInto {
        text,
        field: Some(field),
        replace: lean_replace,
    };
    let unintro = TEXT_INTROS.iter().find_map(|i| body.after(i)).unwrap_or(body).trim();
    if let Some((text, tail)) = quoted(unintro) {
        let tail = tail.trim();
        let field = ["into ", "in to ", "inside ", "in ", "on "]
            .iter()
            .find_map(|loc| tail.after(loc))
            .and_then(|f| text_field(f, ui))?;
        return (!text.is_empty()).then(|| step(text.to_string(), field));
    }
    let mut cuts: Vec<(usize, usize)> = Vec::new();
    for loc in LOCS {
        let mut from = 0;
        while let Some(i) = body.l[from..].find(loc) {
            cuts.push((from + i, loc.len()));
            from += i + 1;
        }
    }
    cuts.sort_by_key(|c| std::cmp::Reverse(c.0));
    for (at, len) in cuts {
        let Some(field) = text_field(body.cut(at + len, body.l.len()), ui) else {
            continue;
        };
        if let Some(text) = literal(body.cut(0, at), verb, false) {
            return Some(step(text, field));
        }
    }
    None
}

/// `in the name field type alice`: (field phrase, text, verb, leans towards replacing).
fn front_locative(p: P<'_>) -> Option<(P<'_>, P<'_>, &'static str, bool)> {
    let rest = ["into ", "inside ", "in ", "on "].iter().find_map(|pre| p.after(pre))?;
    let mut best: Option<(usize, usize, &'static str, bool)> = None;
    for (verb, lean) in TYPE_VERBS {
        for lead in [" ", ", "] {
            let pat = format!("{lead}{verb}");
            if let Some(i) = rest.l.find(&pat)
                && best.is_none_or(|b| i < b.0)
            {
                best = Some((i, pat.len(), verb, *lean));
            }
        }
    }
    let (i, len, verb, lean) = best?;
    Some((rest.cut(0, i), rest.cut(i + len, rest.l.len()), verb, lean))
}

/// `<field> with <text>` (after "fill in").
fn fill_clause(body: P<'_>, ui: &dyn Ui) -> Option<Step> {
    let i = body.l.find(" with ")?;
    let field = text_field(body.cut(0, i), ui)?;
    let text = unquote(body.cut(i + 6, body.l.len()).o).to_string();
    (!text.is_empty()).then_some(Step::TypeInto { text, field: Some(field), replace: true })
}

fn on_off(word: &str) -> Option<bool> {
    match word.trim() {
        "on" | "true" | "yes" | "checked" | "enabled" | "ticked" => Some(true),
        "off" | "false" | "no" | "unchecked" | "disabled" | "unticked" => Some(false),
        _ => None,
    }
}

/// `<target> to <value>` (after "set"): a text field, a switch, or a choice in a list.
fn set_clause(body: P<'_>, ui: &dyn Ui) -> Option<Step> {
    let i = body.l.rfind(" to ")?;
    let target = strip_article(body.cut(0, i));
    let all_words: Vec<&'static str> =
        FIELD_WORDS.iter().chain(CONTAINER_WORDS).chain(CHECK_WORDS).copied().collect();
    let (name, _) = strip_words(target, &all_words);
    let name = strip_article(name);
    let value = body.cut(i + 4, body.l.len()).trim();
    if name.is_empty() || value.is_empty() {
        return None;
    }
    let text = unquote(value.o).to_string();
    if ui.find(name.l, Role::Text) != Hit::No {
        return Some(Step::TypeInto { text, field: Some(name.l.to_string()), replace: true });
    }
    if ui.find(name.l, Role::Check) != Hit::No
        && let Some(on) = on_off(value.l)
    {
        return Some(Step::Check { name: name.l.to_string(), on: Some(on) });
    }
    if ui.find(name.l, Role::Container) != Hit::No {
        return Some(Step::Choose { item: text, from: Some(name.l.to_string()) });
    }
    (ui.find(value.l, Role::Choice) == Hit::Exact).then_some(Step::Choose { item: text, from: None })
}

fn choose_clause(body: P<'_>, ui: &dyn Ui, exact: bool) -> Option<Step> {
    let ok = |h: Hit| h == Hit::Exact || (!exact && h == Hit::Close);
    if !exact {
        for sep in [" in ", " from ", " on ", " under ", " of "] {
            let Some(i) = body.l.rfind(sep) else { continue };
            let (cname, _) = strip_words(strip_article(body.cut(i + sep.len(), body.l.len())), CONTAINER_WORDS);
            let cname = strip_article(cname);
            if cname.is_empty() || ui.find(cname.l, Role::Container) == Hit::No {
                continue;
            }
            let (item, _) = strip_words(strip_article(body.cut(0, i)), ITEM_WORDS);
            if !item.is_empty() {
                return Some(Step::Choose {
                    item: unquote(item.o).to_string(),
                    from: Some(cname.l.to_string()),
                });
            }
        }
    }
    let (item, _) = strip_words(strip_article(body), ITEM_WORDS);
    if item.is_empty() {
        return None;
    }
    let name = unquote(item.o).to_string();
    if ok(ui.find(item.l, Role::Choice)) {
        Some(Step::Choose { item: name, from: None })
    } else if ok(ui.find(item.l, Role::Check)) {
        Some(Step::Check { name, on: Some(true) })
    } else if ok(ui.find(item.l, Role::Click)) {
        Some(Step::Click { name })
    } else if !exact && ui.has_dropdowns() && item.l.split_whitespace().count() <= 3 {
        // A closed drop-down does not list its options: look inside.
        Some(Step::Choose { item: name, from: None })
    } else {
        None
    }
}

#[derive(Clone, Copy, PartialEq)]
enum ClickClass {
    Any,
    /// "press", "hit": a key unless it names a control.
    Press,
    /// "open", "go to": an app or a site unless it names a menu or tab of this window.
    Nav,
}

const CLICK_VERBS: &[(&str, ClickClass)] = &[
    ("click on ", ClickClass::Any),
    ("click ", ClickClass::Any),
    ("tap on ", ClickClass::Any),
    ("tap ", ClickClass::Any),
    ("push ", ClickClass::Any),
    ("press ", ClickClass::Press),
    ("hit ", ClickClass::Press),
    ("open up ", ClickClass::Nav),
    ("open ", ClickClass::Nav),
    ("go to ", ClickClass::Nav),
    ("show ", ClickClass::Nav),
    ("expand ", ClickClass::Nav),
];

/// One command, if it names a control the window has. `exact` takes the name whole and
/// letter for letter ("save and close" is the "Save and close" button, not two commands).
fn clause(p: P<'_>, prev: Option<Verb>, ui: &dyn Ui, exact: bool) -> Option<(Step, Verb)> {
    let p = p.trim();
    if p.is_empty() {
        return None;
    }
    let ok = |h: Hit| h == Hit::Exact || (!exact && h == Hit::Close);

    if !exact {
        if let Some((field, body, verb, lean)) = front_locative(p)
            && let Some(field) = text_field(field, ui)
            && let Some(text) = literal(body, verb, false)
        {
            return Some((Step::TypeInto { text, field: Some(field), replace: lean }, Verb::Type));
        }
        for (verb, lean) in TYPE_VERBS {
            if let Some(body) = p.after(verb) {
                return type_clause(body, verb, *lean, ui).map(|s| (s, Verb::Type));
            }
        }
        for pre in ["fill in ", "fill out ", "fill "] {
            if let Some(body) = p.after(pre) {
                return fill_clause(body, ui).map(|s| (s, Verb::Fill));
            }
        }
        for pre in ["set ", "change "] {
            if let Some(body) = p.after(pre) {
                return set_clause(body, ui).map(|s| (s, Verb::Set));
            }
        }
        for pre in CLEAR_VERBS {
            if let Some(body) = p.after(pre) {
                return text_field(body, ui).map(|f| (Step::Clear { field: Some(f) }, Verb::Clear));
            }
        }
    }

    let check = |body: P<'_>, on: Option<bool>| -> Option<(Step, Verb)> {
        let (name, _) = strip_words(strip_article(body), CHECK_WORDS);
        let name = strip_article(name);
        (!name.is_empty() && ok(ui.find(name.l, Role::Check)))
            .then(|| (Step::Check { name: name.l.to_string(), on }, Verb::Check(on)))
    };
    for (pre, on) in [
        ("uncheck ", Some(false)),
        ("untick ", Some(false)),
        ("disable ", Some(false)),
        ("turn off ", Some(false)),
        ("switch off ", Some(false)),
        ("deselect ", Some(false)),
        ("unselect ", Some(false)),
        ("check ", Some(true)),
        ("tick ", Some(true)),
        ("enable ", Some(true)),
        ("turn on ", Some(true)),
        ("switch on ", Some(true)),
        ("activate ", Some(true)),
        ("toggle ", None),
    ] {
        if let Some(body) = p.after(pre) {
            return check(body, on);
        }
    }
    if let Some(body) = p.after("turn ") {
        for (tail, on) in [(" on", true), (" off", false)] {
            if let Some(name) = body.before(tail) {
                return check(name, Some(on));
            }
        }
    }

    for pre in ["select ", "choose ", "pick "] {
        if let Some(body) = p.after(pre) {
            return choose_clause(body, ui, exact).map(|s| {
                let v = if matches!(s, Step::Click { .. }) { Verb::Click } else { Verb::Choose };
                (s, v)
            });
        }
    }

    for (pre, class) in CLICK_VERBS {
        let Some(body) = p.after(pre) else { continue };
        if *class == ClickClass::Press
            && let Some(combo) = actions::spoken_combo(body.l)
        {
            // A lone "press enter" belongs to the key reflex; inside a chain it is ours.
            return (prev.is_some() && !exact).then(|| {
                let summary = format!("Pressed {combo}");
                (Step::Batch { actions: vec![Action::Keys { combo }], summary }, Verb::Keys)
            });
        }
        let (name, suffix) = strip_words(strip_article(body), CLICK_WORDS);
        let name = strip_article(name);
        if name.is_empty() {
            return None;
        }
        let found = match class {
            ClickClass::Nav => {
                let says_menu = matches!(
                    suffix,
                    Some(" menu" | " tab" | " dropdown" | " drop-down" | " section" | " menu item")
                );
                if says_menu {
                    ok(ui.find(name.l, Role::Click))
                } else {
                    // "open settings" is the Settings app unless nothing else answers to it.
                    ui.find(name.l, Role::Nav) == Hit::Exact && matches!(reflex::plan(p.o), Ok(None))
                }
            }
            _ => ok(ui.find(name.l, Role::Click)),
        };
        return found.then(|| (Step::Click { name: unquote(name.o).to_string() }, Verb::Click));
    }

    // No verb: the clause carries on from the one before ("click view then zoom in").
    match prev? {
        Verb::Click | Verb::Choose => {
            let (name, _) = strip_words(strip_article(p), CLICK_WORDS);
            let name = strip_article(name);
            (!name.is_empty() && ok(ui.find(name.l, Role::Click)))
                .then(|| (Step::Click { name: unquote(name.o).to_string() }, Verb::Click))
        }
        Verb::Type if !exact => type_clause(p, "type ", false, ui).map(|s| (s, Verb::Type)),
        Verb::Fill if !exact => fill_clause(p, ui).map(|s| (s, Verb::Fill)),
        Verb::Set if !exact => set_clause(p, ui).map(|s| (s, Verb::Set)),
        Verb::Check(on) => check(p, on),
        _ => None,
    }
}

/// "click print in the file menu": the menu or tab to open first, and the item to click in it.
fn via_menu<'a>(p: P<'a>, ui: &dyn Ui) -> Option<(String, &'a str)> {
    let body = ["click on ", "click ", "choose ", "select ", "pick ", "press ", "hit ", "tap "]
        .iter()
        .find_map(|v| p.trim().after(v))?;
    for sep in [" in ", " from ", " on ", " under "] {
        let Some(i) = body.l.rfind(sep) else { continue };
        let (holder, suffix) = strip_words(
            strip_article(body.cut(i + sep.len(), body.l.len())),
            &[" menu", " tab", " dropdown", " drop-down", " section"],
        );
        let holder = strip_article(holder);
        let item = strip_article(body.cut(0, i));
        if suffix.is_some()
            && !holder.is_empty()
            && !item.is_empty()
            && ui.find(holder.l, Role::Nav) != Hit::No
        {
            return Some((holder.l.to_string(), item.o));
        }
    }
    None
}

/// Places where one command may end and the next begin, as (end of this, start of next).
fn clause_cuts(low: &str) -> Vec<(usize, usize)> {
    let mut all: Vec<(usize, usize)> = Vec::new();
    for sep in SEPS {
        let mut from = 0;
        while let Some(i) = low[from..].find(sep) {
            all.push((from + i, from + i + sep.len()));
            from += i + 1;
        }
    }
    // Longest separator first at one place; drop the ones that start inside it.
    all.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    let mut out: Vec<(usize, usize)> = Vec::new();
    for c in all {
        if out.last().is_none_or(|last| c.0 >= last.1) {
            out.push(c);
        }
    }
    out
}

/// The window in front is asked before the reflex: it may have the field the words are for, or
/// a dark mode of its own.
fn window_first(plan: &reflex::ReflexPlan) -> bool {
    plan.actions.iter().any(|a| matches!(a, Action::Type { .. } | Action::DarkMode(_)))
}

/// A plain reflex (hotkey phrase, scroll, focus) used as one link of a chain.
fn reflex_link(text: &str) -> Option<(Step, Verb)> {
    let plan = reflex::try_match(text)?;
    plan.actions
        .iter()
        .all(|a| matches!(a, Action::Keys { .. } | Action::Scroll { .. } | Action::ScrollFront { .. } | Action::Wait { .. } | Action::Focus { .. }))
        .then_some((Step::Batch { actions: plan.actions, summary: plan.summary }, Verb::Keys))
}

/// Text for wherever the keyboard is: "in this window enter the words X", `write "X"`,
/// "clear it", and "type X" as a later link of a chain. Takes the whole text; only a
/// trailing "and press enter" is split off.
fn fieldless(p: P<'_>, prev: Option<Verb>, ui: &dyn Ui) -> Option<(Step, Verb, Option<String>)> {
    let (core, enter) = match ENTER_TAILS.iter().find_map(|t| p.before(t)) {
        Some(c) => (c.trim(), true),
        None => (p, false),
    };
    let rest = enter.then(|| "press enter".to_string());
    let typed = |text: String| {
        Some((Step::TypeInto { text, field: None, replace: false }, Verb::Type, rest.clone()))
    };
    if let Some((field, body, verb, _)) = front_locative(core)
        && is_here(field, ui)
        && let Some(text) = literal(body, verb, !verb.starts_with("type"))
    {
        return typed(text);
    }
    for (verb, _) in TYPE_VERBS {
        let Some(body) = core.after(verb) else { continue };
        // a trailing "in this window"
        let mut here = false;
        let mut text_part = body;
        for loc in LOCS {
            if let Some(i) = body.l.rfind(loc)
                && is_here(body.cut(i + loc.len(), body.l.len()), ui)
                && !body.cut(i + loc.len(), body.l.len()).is_empty()
            {
                here = true;
                text_part = body.cut(0, i);
                break;
            }
        }
        let plain_type = verb.starts_with("type") && (here || prev.is_some());
        return literal(text_part, verb, !plain_type).and_then(typed);
    }
    for pre in CLEAR_VERBS {
        if let Some(body) = core.after(pre) {
            let t = strip_article(body).l;
            let here = matches!(t, "it" | "text" | "everything" | "all" | "field" | "box" | "text box" | "all text")
                || is_here(body, ui);
            return here.then(|| (Step::Clear { field: None }, Verb::Clear, rest.clone()));
        }
    }
    None
}

fn clean(text: &str) -> String {
    reflex::strip_conversational_wrappers(text)
        .trim()
        .trim_end_matches(['.', '!', '?'])
        .trim()
        .to_string()
}

/// Cheap test before any window is read: does this start like a command about controls?
pub fn plausible(text: &str) -> bool {
    let low = clean(text).to_ascii_lowercase();
    let starts = |list: &[&str]| list.iter().any(|v| low.starts_with(v));
    TYPE_VERBS.iter().any(|(v, _)| low.starts_with(v))
        || CLICK_VERBS.iter().any(|(v, _)| low.starts_with(v))
        || starts(CLEAR_VERBS)
        || starts(&[
            "in ", "into ", "inside ", "on ", "fill ", "set ", "change ", "check ", "uncheck ",
            "tick ", "untick ", "enable ", "disable ", "turn ", "switch on ", "switch off ",
            "activate ", "toggle ", "deselect ", "unselect ", "select ", "choose ", "pick ",
        ])
        || !clause_cuts(&low).is_empty()
}

/// "type X in the Y field" shaped: when no such field was found, the words must not be
/// typed out letter by letter by the plain "type" reflex.
pub fn names_a_field(text: &str) -> bool {
    let s = clean(text);
    let low = s.to_ascii_lowercase();
    let p = P { o: &s, l: &low };
    let Some(body) = TYPE_VERBS.iter().find_map(|(v, _)| p.after(v)) else {
        return false;
    };
    if quoted(body).is_some_and(|(_, tail)| tail.is_empty()) {
        return false;
    }
    LOCS.iter().any(|loc| {
        body.l.rfind(loc).is_some_and(|i| {
            let (_, suffix) = strip_words(body.cut(i + loc.len(), body.l.len()), FIELD_WORDS);
            suffix.is_some()
        })
    })
}

/// The next command of `text`, the verb it used, and the text that is left after it.
/// `prev` is the verb of the step that ran just before (none for the first).
pub fn next_step(text: &str, prev: Option<Verb>, ui: &dyn Ui) -> Option<(Step, Verb, Option<String>)> {
    let s = clean(text);
    if s.is_empty() || s.len() > 240 {
        return None;
    }
    // A phrase the key reflexes own ("select all", "open the start menu") stays theirs.
    if prev.is_none()
        && let Some(plan) = reflex::try_match(&s)
        && !window_first(&plan)
    {
        return None;
    }
    let low = s.to_ascii_lowercase();
    let p = P { o: &s, l: &low };
    if let Some((step, verb)) = clause(p, prev, ui, true) {
        return Some((step, verb, None));
    }
    let mut ends = clause_cuts(&low);
    ends.push((s.len(), s.len()));
    for (end, next) in ends {
        let rest = s[next..].trim();
        let rest = (!rest.is_empty()).then(|| rest.to_string());
        let head = p.cut(0, end);
        if let Some((step, verb)) = clause(head, prev, ui, false) {
            return Some((step, verb, rest));
        }
        if let Some((menu, item)) = via_menu(head, ui) {
            let then = match rest {
                Some(rest) => format!("click {item} then {rest}"),
                None => format!("click {item}"),
            };
            return Some((Step::Click { name: menu }, Verb::Click, Some(then)));
        }
        if (prev.is_some() || rest.is_some())
            && let Some((step, verb)) = reflex_link(head.o)
        {
            return Some((step, verb, rest));
        }
    }
    fieldless(p, prev, ui)
}

/// Wait for `ready`, asking every `every_ms`, for at most `max_ms`: a step goes on the moment
/// the window has caught up, instead of after a fixed pause sized for the slowest app.
fn wait_until(max_ms: u64, every_ms: u64, mut ready: impl FnMut() -> bool) -> bool {
    let end = Instant::now() + Duration::from_millis(max_ms);
    loop {
        if ready() {
            return true;
        }
        if Instant::now() >= end {
            return false;
        }
        std::thread::sleep(Duration::from_millis(every_ms));
    }
}

/// What a step needs to act on the desktop.
pub struct Exec<'a> {
    pub monitor: Rect,
    /// Display scale of that monitor in percent (100, 150, 200 ...).
    pub scale: u32,
    pub speed: Speed,
    pub takeover: &'a TakeoverHandle,
    pub extra_private: &'a [String],
    pub dry_run: bool,
    pub hooks: &'a mut dyn ActionHooks,
}

impl Exec<'_> {
    fn act(&mut self, actions: &[Action]) -> Result<(), Fail> {
        let out = actions::run_batch(
            actions,
            self.monitor,
            self.speed,
            self.takeover,
            self.extra_private,
            self.dry_run,
            self.hooks,
        );
        match out.stopped {
            Some(why) => Err(Fail::Blocked(why)),
            None => Ok(()),
        }
    }

    /// A real click on the control (privacy and spend checks included), scrolled into view
    /// first when it is not on screen.
    fn click(&mut self, c: &Control) -> Result<(), Fail> {
        let mut c = c.clone();
        if !c.visible && !self.dry_run {
            // Listed but not shown: a row scrolled out of its list, or an item of a menu
            // that is still opening.
            c.scroll_into_view();
            wait_until(1_000, 20, || {
                c.refresh();
                c.visible = c.visible || c.is_under_its_center();
                c.visible
            });
        }
        if !c.visible {
            return Err(Fail::Missing(format!("{:?} is not on screen", c.name)));
        }
        let (x, y) = c.center();
        self.act(&[Action::Click { x, y, button: "left".into(), count: 1, normalized: false }])
    }

    fn keys(&mut self, combo: &str) -> Result<(), Fail> {
        self.act(&[Action::Keys { combo: combo.into() }])
    }

    /// Put the keyboard into a text control.
    fn enter_field(&mut self, c: &Control) -> Result<(), Fail> {
        if c.has_focus() {
            return Ok(());
        }
        self.click(c)?;
        if !self.dry_run && !wait_until(120, 5, || c.has_focus()) {
            c.focus();
            wait_until(80, 5, || c.has_focus());
        }
        Ok(())
    }

    fn single_line(&self, c: &Control) -> bool {
        c.rect.h() <= (44 * self.scale.max(100) / 100) as i32
    }
}

fn shown_name(c: &Control) -> String {
    if c.name.is_empty() { "the text field".to_string() } else { c.name.clone() }
}

/// Where text with no field named goes: the text control that has the keyboard, else the
/// window's one editor. `Ok(None)` = type where the keyboard is (a canvas, a terminal).
fn keyboard_target(snap: &Snapshot) -> Result<Option<&Control>, Fail> {
    let focused = controls::focused();
    if matches!(focused, Some((Kind::Text, _))) {
        return Ok(None);
    }
    if let Some(c) = snap.main_editor() {
        return Ok(Some(c));
    }
    match focused {
        Some((kind, name)) if kind.eats_typing() => Err(Fail::Blocked(format!(
            "not typed: the keyboard is on the {} {name:?}, not in a text field. Say which field",
            kind.label()
        ))),
        _ => Ok(None),
    }
}

/// Why a step did not run.
#[derive(Clone, Debug, PartialEq)]
pub enum Fail {
    /// Refused or interrupted (privacy, a spend not confirmed, the user took over).
    Blocked(String),
    /// The control was not there to act on; another way may still work.
    Missing(String),
}

impl Fail {
    pub fn text(&self) -> &str {
        match self {
            Fail::Blocked(s) | Fail::Missing(s) => s,
        }
    }
}

/// Run one step against the controls in `snap`. `Ok` is the line to tell the user.
pub fn run_step(step: &Step, snap: &Snapshot, x: &mut Exec<'_>) -> Result<String, Fail> {
    match step {
        Step::TypeInto { text, field: Some(field), replace } => {
            let (c, _) = snap
                .best(field, Role::Text)
                .ok_or_else(|| Fail::Missing(format!("no text field {field:?}")))?;
            x.enter_field(c)?;
            // A click lands in the middle of what is already there: go to the end, or take
            // it all when the command sets a one-line field.
            x.keys(if *replace && x.single_line(c) { "ctrl+a" } else { "ctrl+end" })?;
            x.act(&[Action::Type { text: text.clone() }])?;
            Ok(format!("Typed {text:?} into {}", shown_name(c)))
        }
        Step::TypeInto { text, field: None, .. } => {
            let target = keyboard_target(snap)?;
            if let Some(c) = target {
                x.enter_field(c)?;
                x.keys("ctrl+end")?;
            }
            x.act(&[Action::Type { text: text.clone() }])?;
            Ok(match target {
                Some(c) => format!("Typed {text:?} into {}", shown_name(c)),
                None => format!("Typed {text:?}"),
            })
        }
        Step::Clear { field } => {
            let target = match field {
                Some(f) => Some(
                    snap.best(f, Role::Text).ok_or_else(|| Fail::Missing(format!("no text field {f:?}")))?.0,
                ),
                None => keyboard_target(snap)?,
            };
            if let Some(c) = target {
                x.enter_field(c)?;
            }
            x.keys("ctrl+a")?;
            x.keys("delete")?;
            Ok(match target {
                Some(c) => format!("Cleared {}", shown_name(c)),
                None => "Cleared the text".to_string(),
            })
        }
        Step::Check { name, on } => {
            let (c, _) = snap
                .best(name, Role::Check)
                .ok_or_else(|| Fail::Missing(format!("no check box {name:?}")))?;
            let before = c.checked();
            if on.is_some() && before == *on {
                let state = if *on == Some(true) { "on" } else { "off" };
                return Ok(format!("{} is already {state}", c.name));
            }
            x.click(c)?;
            if !x.dry_run && before.is_some() {
                wait_until(200, 5, || c.checked() != before);
            }
            let mut now = c.checked();
            if !x.dry_run && now.is_some() && now == before {
                // The click missed the box (a wide row): flip it directly.
                c.toggle();
                wait_until(150, 5, || c.checked() != before);
                now = c.checked();
                if now == before {
                    return Err(Fail::Missing(format!("{} did not change", c.name)));
                }
            }
            let is_on = now.or(*on).unwrap_or(true);
            Ok(format!("{} {}", if is_on { "Checked" } else { "Unchecked" }, c.name))
        }
        Step::Choose { item, from } => choose(item, from.as_deref(), snap, x),
        Step::Click { name } => {
            let (c, _) = snap.best(name, Role::Click).ok_or_else(|| Fail::Missing(format!("no control {name:?}")))?;
            x.click(c)?;
            Ok(format!("Clicked {}", c.name))
        }
        Step::Batch { actions, summary } => {
            x.act(actions)?;
            Ok(summary.clone())
        }
    }
}

/// What [`run`] got done.
#[derive(Debug, Default)]
pub struct Outcome {
    /// One line per step that ran.
    pub done: Vec<String>,
    /// What is still to do, for the reflexes and the model. `None` = all of it is done.
    pub rest: Option<String>,
    pub failed: Option<Fail>,
}

impl Outcome {
    pub fn summary(&self) -> String {
        self.done.join(". ")
    }
}

/// Run as much of `text` as names controls of the window in front, one step at a time.
pub fn run(text: &str, x: &mut Exec<'_>) -> Outcome {
    let mut out = Outcome { rest: Some(text.to_string()), ..Outcome::default() };
    if !plausible(text) {
        return out;
    }
    // "open notepad", "scroll down", "search youtube for cats" are settled without a look
    // at the window: do not spend the 60-100 ms it takes to read one.
    let low = text.to_ascii_lowercase();
    let names_menu = [" menu", " tab", " dropdown", " drop-down"].iter().any(|w| low.contains(w));
    if !names_menu
        && let Ok(Some(plan)) = reflex::plan(text)
        && !window_first(&plan)
    {
        return out;
    }
    let mut prev: Option<Verb> = None;
    while let Some(text) = out.rest.clone() {
        // After a step the next control may still be on its way (a menu opening).
        let end = Instant::now() + Duration::from_millis(if prev.is_some() { 1_200 } else { 0 });
        let t_read = Instant::now();
        let found = loop {
            let Some(snap) = controls::snapshot(x.extra_private) else { break None };
            if let Some(hit) = next_step(&text, prev, &snap) {
                break Some((snap, hit));
            }
            if Instant::now() >= end {
                break None;
            }
            std::thread::sleep(Duration::from_millis(30));
        };
        let Some((snap, (step, verb, tail))) = found else { break };
        let read_ms = t_read.elapsed().as_millis();
        let t_step = Instant::now();
        let ran = run_step(&step, &snap, x);
        eprintln!(
            "[window] {} controls read+matched in {read_ms} ms, step in {} ms",
            snap.controls.len(),
            t_step.elapsed().as_millis()
        );
        match ran {
            Ok(line) => {
                out.done.push(line);
                prev = Some(verb);
                out.rest = tail;
            }
            Err(fail) => {
                out.failed = Some(fail);
                break;
            }
        }
        if out.rest.is_some() {
            // Long enough for the click to be taken; what the next step needs is waited for
            // by name above.
            std::thread::sleep(Duration::from_millis(40));
        }
    }
    out
}

/// Click an option by name; `Ok(None)` when this window shows no such option.
fn pick_option(item: &str, inside: Option<&Control>, snap: &Snapshot, x: &mut Exec<'_>) -> Result<Option<String>, Fail> {
    let mut options: Vec<(&Control, u32)> = snap
        .controls
        .iter()
        .filter(|c| c.kind.is(Role::Choice))
        .filter_map(|c| {
            let s = controls::name_score(item, &c.name);
            (s >= 70).then_some((c, s))
        })
        .collect();
    let in_box = |c: &Control| {
        inside.is_some_and(|b| {
            let (cx, cy) = c.center();
            c.visible && b.rect.contains(cx, cy)
        })
    };
    options.sort_by_key(|(c, s)| std::cmp::Reverse((*s, in_box(c), c.visible, c.kind != Kind::MenuItem)));
    let Some((c, _)) = options.first() else {
        return Ok(None);
    };
    match x.click(c) {
        Ok(()) => {}
        Err(blocked @ Fail::Blocked(_)) => return Err(blocked),
        // Not scrollable into view (a list that draws its own rows): select it directly.
        Err(missing) => {
            if x.dry_run || !c.select() {
                return Err(missing);
            }
        }
    }
    Ok(Some(c.name.clone()))
}

fn choose(item: &str, from: Option<&str>, snap: &Snapshot, x: &mut Exec<'_>) -> Result<String, Fail> {
    let container = from.and_then(|f| snap.best(f, Role::Container)).map(|(c, _)| c);
    let said = |picked: &str, c: Option<&Control>| match c {
        Some(c) if !c.name.is_empty() => format!("Selected {picked} in {}", c.name),
        _ => format!("Selected {picked}"),
    };
    // A drop-down keeps its options to itself until it is open.
    let combos: Vec<&Control> = match container {
        Some(c) if c.kind == Kind::Combo => vec![c],
        Some(_) => Vec::new(),
        None => snap.controls.iter().filter(|c| c.kind == Kind::Combo && c.visible).take(3).collect(),
    };
    if container.is_none_or(|c| c.kind != Kind::Combo)
        && let Some(picked) = pick_option(item, container, snap, x)?
    {
        return Ok(said(&picked, container));
    }
    let rows = |s: &Snapshot| s.controls.iter().filter(|c| c.kind == Kind::ListItem && c.visible).count();
    let rows_before = rows(snap);
    for combo in combos {
        x.click(combo)?;
        let opened = Instant::now();
        let end = opened + Duration::from_millis(1_200);
        let mut tried_expand = false;
        loop {
            std::thread::sleep(Duration::from_millis(30));
            if let Some(open) = controls::snapshot(x.extra_private) {
                if let Some(picked) = pick_option(item, None, &open, x)? {
                    return Ok(said(&picked, Some(combo)));
                }
                if rows(&open) > rows_before {
                    // Its list is open and readable, and the option is not in it.
                    break;
                }
            }
            if !tried_expand && !x.dry_run && opened.elapsed() >= Duration::from_millis(250) {
                tried_expand = true;
                combo.expand();
            }
            if Instant::now() >= end {
                break;
            }
        }
        let _ = x.keys("escape");
    }
    Err(Fail::Missing(match from {
        Some(f) => format!("no option {item:?} in {f}"),
        None => format!("no option {item:?}"),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake(Vec<(&'static str, Kind)>);

    impl Ui for Fake {
        fn find(&self, name: &str, role: Role) -> Hit {
            let best = self
                .0
                .iter()
                .filter(|(_, k)| k.is(role))
                .map(|(n, _)| controls::name_score(name, n))
                .max()
                .unwrap_or(0);
            match best {
                100 => Hit::Exact,
                s if s >= 70 => Hit::Close,
                _ => Hit::No,
            }
        }

        fn is_window(&self, name: &str) -> bool {
            name == "gym"
        }

        fn has_dropdowns(&self) -> bool {
            self.0.iter().any(|(_, k)| *k == Kind::Combo)
        }
    }

    fn form() -> Fake {
        Fake(vec![
            ("Name", Kind::Text),
            ("City", Kind::Text),
            ("Notes", Kind::Text),
            ("Remember me", Kind::Check),
            ("Dark mode", Kind::Check),
            ("Size", Kind::Group),
            ("Small", Kind::Radio),
            ("Large", Kind::Radio),
            ("Color", Kind::Combo),
            ("Mango", Kind::ListItem),
            ("Save", Kind::Button),
            ("Save and close", Kind::Button),
            ("Refresh", Kind::Button),
            ("File", Kind::MenuItem),
            ("Edit", Kind::MenuItem),
            ("Print", Kind::MenuItem),
            ("Zoom in", Kind::MenuItem),
        ])
    }

    /// Every step of a command, in order, until nothing is left.
    fn steps(text: &str) -> Vec<Step> {
        let ui = form();
        let mut out = Vec::new();
        let (mut rest, mut prev) = (Some(text.to_string()), None);
        while let Some(t) = rest.take() {
            let Some((step, verb, tail)) = next_step(&t, prev, &ui) else {
                out.push(Step::Click { name: format!("UNPARSED: {t}") });
                break;
            };
            out.push(step);
            prev = Some(verb);
            rest = tail;
        }
        out
    }

    fn typed(text: &str, field: Option<&str>, replace: bool) -> Step {
        Step::TypeInto { text: text.into(), field: field.map(str::to_string), replace }
    }

    fn click(name: &str) -> Step {
        Step::Click { name: name.into() }
    }

    fn enter() -> Step {
        Step::Batch { actions: vec![Action::Keys { combo: "enter".into() }], summary: "Pressed enter".into() }
    }

    /// `cargo test --release --lib decision_cost -- --ignored --nocapture`: how long it takes
    /// to decide what a sentence means, without touching the desktop.
    #[test]
    #[ignore]
    fn decision_cost() {
        let ui = form();
        let prompts = [
            "type alice in the name field",
            "check remember me",
            "open the file menu and click print",
            "scroll down",
            "open notepad",
            "find the doc that has invoice in it",
        ];
        for p in prompts {
            let _ = (next_step(p, None, &ui), reflex::plan(p), crate::files::parse(p));
        }
        for p in prompts {
            let n = 2_000u32;
            let t = Instant::now();
            for _ in 0..n {
                std::hint::black_box(next_step(std::hint::black_box(p), None, &ui));
            }
            let window = t.elapsed() / n;
            let t = Instant::now();
            for _ in 0..n {
                let _ = std::hint::black_box(reflex::plan(std::hint::black_box(p)));
            }
            let plan = t.elapsed() / n;
            let t = Instant::now();
            for _ in 0..n {
                std::hint::black_box(crate::files::parse(std::hint::black_box(p)));
            }
            println!("{p:42} window {window:>9.1?}  reflex {plan:>9.1?}  files {:>9.1?}", t.elapsed() / n);
        }
    }

    #[test]
    fn text_goes_to_the_field_that_is_named() {
        assert_eq!(steps("type alice in the name field"), [typed("alice", Some("name"), false)]);
        assert_eq!(steps("Type Paris into the city box."), [typed("Paris", Some("city"), false)]);
        assert_eq!(steps("write buy milk in notes"), [typed("buy milk", Some("notes"), false)]);
        assert_eq!(
            steps("enter the words hello world in the notes box"),
            [typed("hello world", Some("notes"), true)]
        );
        assert_eq!(steps("put 42 in the name field"), [typed("42", Some("name"), true)]);
        assert_eq!(steps("in the name field type alice"), [typed("alice", Some("name"), false)]);
        // "and" inside the text stays text; the last "in" is the one that names the field
        assert_eq!(
            steps("type salt and pepper in the notes box"),
            [typed("salt and pepper", Some("notes"), false)]
        );
        assert_eq!(steps("type log in in the name field"), [typed("log in", Some("name"), false)]);
        assert_eq!(
            steps("type \"I live in the city\" in notes"),
            [typed("I live in the city", Some("notes"), false)]
        );
        assert_eq!(
            steps("type alice in the name field and press enter"),
            [typed("alice", Some("name"), false), enter()]
        );
        assert_eq!(
            steps("fill in name with Bob and city with Oslo"),
            [typed("Bob", Some("name"), true), typed("Oslo", Some("city"), true)]
        );
        assert_eq!(steps("set the name to Carol"), [typed("Carol", Some("name"), true)]);
        assert_eq!(steps("clear the notes box"), [Step::Clear { field: Some("notes".into()) }]);
    }

    #[test]
    fn text_with_no_field_goes_where_the_keyboard_is() {
        assert_eq!(
            steps("in this window enter the words hello world"),
            [typed("hello world", None, false)]
        );
        assert_eq!(
            steps("in this gym window, enter the words salt and pepper and press enter"),
            [typed("salt and pepper", None, false), enter()]
        );
        assert_eq!(steps("type hello in this window"), [typed("hello", None, false)]);
        assert_eq!(steps("write \"hello there\""), [typed("hello there", None, false)]);
        assert_eq!(steps("clear it"), [Step::Clear { field: None }]);
        assert_eq!(
            steps("click on the name field and type salt and pepper"),
            [click("name"), typed("salt and pepper", None, false)]
        );
    }

    #[test]
    fn what_is_not_about_a_control_is_left_alone() {
        let ui = form();
        for text in [
            "type hello world",            // the plain type reflex
            "write a poem about cats",     // a request, not text
            "in notes write a haiku",      // same, with a field
            "check my email",              // not a check box
            "select all",                  // a hotkey phrase
            "open notepad",                // an app
            "open the start menu",         // a hotkey phrase
            "press enter",                 // a key
            "click the red button",        // needs eyes
            "type alice in the phone field", // no such field
            "turn on wifi",
        ] {
            assert_eq!(next_step(text, None, &ui), None, "{text}");
        }
        assert!(names_a_field("type alice in the phone field"));
        assert!(!names_a_field("type hello world"));
        assert!(!names_a_field("type \"alice in the phone field\""));
    }

    #[test]
    fn boxes_choices_and_clicks() {
        let check = |name: &str, on| Step::Check { name: name.into(), on };
        assert_eq!(steps("check the remember me box"), [check("remember me", Some(true))]);
        assert_eq!(steps("tick dark mode"), [check("dark mode", Some(true))]);
        assert_eq!(steps("uncheck dark mode"), [check("dark mode", Some(false))]);
        assert_eq!(steps("turn dark mode off"), [check("dark mode", Some(false))]);
        assert_eq!(steps("toggle dark mode"), [check("dark mode", None)]);
        assert_eq!(steps("set dark mode to on"), [check("dark mode", Some(true))]);
        let choose = |item: &str, from: Option<&str>| Step::Choose {
            item: item.into(),
            from: from.map(str::to_string),
        };
        assert_eq!(steps("set the size to large"), [choose("large", Some("size"))]);
        assert_eq!(steps("select small"), [choose("small", None)]);
        assert_eq!(steps("select mango"), [choose("mango", None)]);
        assert_eq!(steps("choose blue in the color dropdown"), [choose("blue", Some("color"))]);
        assert_eq!(steps("set color to green"), [choose("green", Some("color"))]);
        assert_eq!(steps("pick Blue from color"), [choose("Blue", Some("color"))]);
        // not listed anywhere: it may be inside the closed drop-down
        assert_eq!(steps("choose yellow"), [choose("yellow", None)]);
        assert_eq!(next_step("choose a good name for my new file", None, &form()), None);

        assert_eq!(steps("press the save button"), [click("save")]);
        assert_eq!(steps("click save then click refresh"), [click("save"), click("refresh")]);
        // a control called exactly that wins over splitting on "and"
        assert_eq!(steps("click save and close"), [click("save and close")]);
        assert_eq!(steps("open the file menu and click print"), [click("file"), click("print")]);
        assert_eq!(steps("click file then print"), [click("file"), click("print")]);
        assert_eq!(steps("go to edit and choose zoom in"), [click("edit"), choose("zoom in", None)]);
        assert_eq!(steps("click print in the file menu"), [click("file"), click("print")]);
        assert_eq!(
            steps("choose Zoom in from the edit menu and click save"),
            [click("edit"), click("Zoom in"), click("save")]
        );
        // several kinds of step in one sentence
        assert_eq!(
            steps("type alice in the name field, then check remember me and click save"),
            [typed("alice", Some("name"), false), check("remember me", Some(true)), click("save")]
        );
    }
}

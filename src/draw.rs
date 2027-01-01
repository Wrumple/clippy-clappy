//! "Draw a cat", "circle the save button", "draw an arrow to the price": what a sentence asks to
//! have drawn, and the picture for it. No model: the words are looked up ([`WORDS`]) and the
//! picture comes from the emoji font Windows has ([`crate::ink`]). A subject with no picture of
//! its own is the engine's to ask the model about (which emoji show it), never a reason to click.

use crate::capture::{Image, Rect, WicEncoder};
use crate::ink::{self, Part, Rgb, Sketch};
use crate::reflex::strip_conversational_wrappers;
use std::path::PathBuf;
use std::sync::OnceLock;

/// `<code point in hex> <name>`, one picture a line: every single glyph Segoe UI Emoji has in
/// colour, by its Unicode name.
const WORDS: &str = include_str!("pictures.txt");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    Ring,
    Box,
    Arrow,
    Underline,
    Highlight,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    /// What the caller has picked ("circle this"); with nothing picked, the window in front.
    This,
    /// Something on the screen, by its name or its look.
    Named(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScreenSpot {
    Center,
    Top,
    Bottom,
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextSize {
    Small,
    Medium,
    Large,
    Huge,
}

impl TextSize {
    pub fn px(self) -> f32 {
        match self {
            Self::Small => 18.0,
            Self::Medium => 26.0,
            Self::Large => 36.0,
            Self::Huge => 52.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ask {
    Clear,
    Mark { mark: Mark, on: Target, from: Option<Target>, every: bool, rgb: Option<Rgb> },
    Draw { subject: String, paint: bool },
    Text { text: String, at: ScreenSpot, rgb: Option<Rgb>, size: TextSize },
    Callout { target: Target, text: String, number: Option<u32>, rgb: Option<Rgb> },
    Workflow { title: String, steps: Vec<String>, target_page: Option<String>, rgb: Option<Rgb> },
}

const COLOURS: &[(&str, Rgb)] = &[
    ("red", (239, 68, 68)),
    ("orange", (249, 115, 22)),
    ("yellow", (250, 204, 21)),
    ("gold", (234, 179, 8)),
    ("green", (34, 197, 94)),
    ("teal", (20, 184, 166)),
    ("cyan", (34, 211, 238)),
    ("blue", (59, 130, 246)),
    ("navy", (30, 58, 138)),
    ("purple", (147, 51, 234)),
    ("violet", (139, 92, 246)),
    ("pink", (236, 72, 153)),
    ("magenta", (217, 70, 239)),
    ("brown", (146, 84, 40)),
    ("black", (24, 24, 27)),
    ("white", (250, 250, 250)),
    ("gray", (148, 148, 156)),
    ("grey", (148, 148, 156)),
    ("silver", (190, 194, 204)),
];

fn colour(word: &str) -> Option<Rgb> {
    COLOURS.iter().find(|(n, _)| *n == word).map(|c| c.1)
}

fn words_of(s: &str) -> Vec<&str> {
    s.split(|c: char| c.is_whitespace() || c == ',').filter(|w| !w.is_empty()).collect()
}

fn strip_any<'a>(s: &'a str, starts: &[&str]) -> Option<&'a str> {
    starts.iter().find_map(|p| {
        let rest = s.strip_prefix(p)?;
        (rest.is_empty() || rest.starts_with(' ')).then(|| rest.trim_start())
    })
}

fn no_article(s: &str) -> &str {
    strip_any(s.trim(), &["the", "a", "an", "my", "me a", "me an", "me the", "me", "some"]).unwrap_or(s.trim())
}

fn target(raw: &str) -> Option<(Target, bool)> {
    let mut s = raw.trim();
    for tail in [" on the screen", " on my screen", " on screen", " here", " for me", " please", " is", " are"] {
        s = s.strip_suffix(tail).unwrap_or(s).trim_end();
    }
    let (rest, every) = match strip_any(s, &["all of the", "all the", "all", "every", "each"]) {
        Some(r) => (r, true),
        None => (s, false),
    };
    let named = no_article(rest);
    if named.is_empty() {
        return None;
    }
    let this = matches!(
        named,
        "this" | "that" | "it" | "here" | "selection" | "pick" | "area" | "this area" | "this part"
            | "this text" | "this window" | "window" | "what i picked" | "what i selected"
    );
    Some((if this { Target::This } else { Target::Named(named.to_string()) }, every))
}

/// The shape a word names when something is to be marked with it.
fn mark_named(word: &str) -> Option<Mark> {
    Some(match word {
        "circle" | "ring" | "oval" => Mark::Ring,
        "box" | "square" | "rectangle" | "frame" | "border" => Mark::Box,
        "arrow" => Mark::Arrow,
        "line" | "underline" => Mark::Underline,
        "highlight" => Mark::Highlight,
        _ => return None,
    })
}

fn extract_spot_and_color(raw: &str) -> (String, ScreenSpot, Option<Rgb>, TextSize) {
    let mut s = raw.trim().to_string();
    let mut spot = ScreenSpot::Center;
    let mut rgb = None;
    let mut size = TextSize::Medium;
    loop {
        let low = s.to_lowercase();
        let mut changed = false;
        for (phrase, sp) in [
            (" on the top left of the screen", ScreenSpot::TopLeft),
            (" on the top right of the screen", ScreenSpot::TopRight),
            (" on the bottom left of the screen", ScreenSpot::BottomLeft),
            (" on the bottom right of the screen", ScreenSpot::BottomRight),
            (" in the top left corner", ScreenSpot::TopLeft),
            (" in the top right corner", ScreenSpot::TopRight),
            (" in the bottom left corner", ScreenSpot::BottomLeft),
            (" in the bottom right corner", ScreenSpot::BottomRight),
            (" at the top left", ScreenSpot::TopLeft),
            (" at the top right", ScreenSpot::TopRight),
            (" at the bottom left", ScreenSpot::BottomLeft),
            (" at the bottom right", ScreenSpot::BottomRight),
            (" on the top left", ScreenSpot::TopLeft),
            (" on the top right", ScreenSpot::TopRight),
            (" on the bottom left", ScreenSpot::BottomLeft),
            (" on the bottom right", ScreenSpot::BottomRight),
            (" top left", ScreenSpot::TopLeft),
            (" top right", ScreenSpot::TopRight),
            (" bottom left", ScreenSpot::BottomLeft),
            (" bottom right", ScreenSpot::BottomRight),
            (" at the top of the screen", ScreenSpot::Top),
            (" at the bottom of the screen", ScreenSpot::Bottom),
            (" on the top of the screen", ScreenSpot::Top),
            (" on the bottom of the screen", ScreenSpot::Bottom),
            (" in the center of the screen", ScreenSpot::Center),
            (" in the middle of the screen", ScreenSpot::Center),
            (" on the screen", ScreenSpot::Center),
            (" on my screen", ScreenSpot::Center),
            (" on screen", ScreenSpot::Center),
            (" at the top", ScreenSpot::Top),
            (" at the bottom", ScreenSpot::Bottom),
        ] {
            if low.ends_with(phrase) {
                if sp != ScreenSpot::Center || spot == ScreenSpot::Center {
                    spot = sp;
                }
                let cut = s.len() - phrase.len();
                s.truncate(cut);
                s = s.trim_end().to_string();
                changed = true;
                break;
            }
        }
        if !changed {
            let low2 = s.to_lowercase();
            if let Some((head, last)) = low2.rsplit_once(' ')
                && let Some(c) = colour(last)
                && head.ends_with(" in")
            {
                rgb = Some(c);
                let cut = s.len() - last.len() - 3;
                s.truncate(cut);
                s = s.trim_end().to_string();
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let low = s.to_lowercase();
    for (pref, sz) in [
        ("huge ", TextSize::Huge),
        ("giant ", TextSize::Huge),
        ("big ", TextSize::Large),
        ("large ", TextSize::Large),
        ("small ", TextSize::Small),
        ("tiny ", TextSize::Small),
    ] {
        if low.starts_with(pref) {
            size = sz;
            s = s[pref.len()..].trim().to_string();
            break;
        }
    }
    (s, spot, rgb, size)
}

/// Split explicit workflow steps from `"Login -> Dashboard -> Export"` or `"1. Open, 2. Pick, 3. Save"`.
pub fn parse_workflow_steps(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    // Arrow-separated steps on one or more lines: `A -> B -> C` or `A => B` or `A → B`
    let has_arrow = trimmed.contains("->") || trimmed.contains('→') || trimmed.contains("=>");
    let parts: Vec<String> = if has_arrow {
        trimmed
            .replace('→', "->")
            .replace("=>", "->")
            .split("->")
            .flat_map(|chunk| chunk.lines())
            .map(|s| s.trim().trim_matches(['"', '\'', '.', ',', ';']).trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    } else if trimmed.lines().count() >= 2 {
        trimmed
            .lines()
            .map(|l| {
                let l = l.trim();
                let l = l.trim_start_matches(|c: char| c.is_ascii_digit() || matches!(c, '.' | ')' | '-' | '*' | '•' | ' '));
                l.trim().trim_matches(['"', '\'']).to_string()
            })
            .filter(|s| !s.is_empty())
            .collect()
    } else {
        Vec::new()
    };
    parts
        .into_iter()
        .map(|s| {
            let s = s.trim_start_matches(|c: char| c.is_ascii_digit() || matches!(c, '.' | ')' | ' '));
            s.chars().take(44).collect::<String>()
        })
        .filter(|s| !s.is_empty())
        .take(8)
        .collect()
}

/// Parse `"put \"Hello\" on screen"`, `"write Standup at 3pm on top right of screen"`, etc.
fn parse_screen_text(orig_first: &str, low: &str) -> Option<Ask> {
    let has_screen_cue = low.contains("on screen")
        || low.contains("on the screen")
        || low.contains("on my screen")
        || low.contains("of the screen")
        || low.contains("of my screen")
        || low.contains("sticky note")
        || low.starts_with("put text ")
        || low.starts_with("show text ")
        || low.starts_with("display text ");
    if !has_screen_cue {
        return None;
    }
    let stripped = strip_conversational_wrappers(orig_first);
    let clean_orig = stripped
        .trim_end_matches(['.', '!', '?'])
        .trim();
    let low_clean = clean_orig.to_lowercase();
    let prefixes = [
        "put a sticky note on screen saying",
        "put a sticky note on the screen saying",
        "put a sticky note on my screen saying",
        "put a sticky note saying",
        "put a note on screen saying",
        "put a note on the screen saying",
        "put a note on my screen saying",
        "put the text",
        "put text",
        "show the text",
        "show text",
        "display the text",
        "display text",
        "write the text",
        "write text",
        "put",
        "write",
        "show",
        "display",
    ];
    let matched = prefixes.iter().find(|p| {
        low_clean.starts_with(*p)
            && low_clean
                .as_bytes()
                .get(p.len())
                .is_some_and(|b| *b == b' ' || *b == b':')
    })?;
    let rest_orig = clean_orig[matched.len()..].trim().trim_start_matches(':').trim();
    let (body, spot, rgb, size) = extract_spot_and_color(rest_orig);
    // Strip optional leading "saying " / "that says "
    let body_low = body.to_lowercase();
    let body = if let Some(r) = strip_any(&body_low, &["saying", "that says", "reading"]) {
        let drop_n = body.len() - r.len();
        body[drop_n..].trim().to_string()
    } else {
        body
    };
    let text = body
        .trim_matches(['"', '\'', '\u{201C}', '\u{201D}'])
        .trim()
        .to_string();
    // Don't hijack "put a green box around ..." or "put a red circle on ..."
    let tl = text.to_lowercase();
    if text.is_empty()
        || tl.starts_with("a red ")
        || tl.starts_with("a green ")
        || tl.starts_with("a blue ")
        || tl.starts_with("a yellow ")
        || mark_named(tl.split_whitespace().next().unwrap_or("")).is_some()
        || (tl.starts_with("a ") && mark_named(tl.split_whitespace().nth(1).unwrap_or("")).is_some())
        || (tl.starts_with("an ") && mark_named(tl.split_whitespace().nth(1).unwrap_or("")).is_some())
    {
        return None;
    }
    Some(Ask::Text {
        text: text.chars().take(160).collect(),
        at: spot,
        rgb,
        size,
    })
}

/// Parse `"label the Save button as Click here"` or `"callout Settings: Change theme"`.
fn parse_callout(orig_first: &str) -> Option<Ask> {
    let stripped = strip_conversational_wrappers(orig_first);
    let clean_orig = stripped
        .trim_end_matches(['.', '!', '?'])
        .trim();
    let low = clean_orig.to_lowercase();
    let pref = [
        "put a label on",
        "put label on",
        "add a callout to",
        "add a label to",
        "annotate",
        "callout",
        "label",
    ]
    .iter()
    .find(|p| low.starts_with(*p) && low.as_bytes().get(p.len()).is_some_and(|b| *b == b' '))?;
    let rest = clean_orig[pref.len()..].trim();
    let rest_low = rest.to_lowercase();
    for sep in [" saying ", " as ", " with ", ": "] {
        if let Some(pos) = rest_low.find(sep) {
            let lhs = rest[..pos].trim();
            let rhs = rest[pos + sep.len()..]
                .trim()
                .trim_matches(['"', '\'', '\u{201C}', '\u{201D}'])
                .trim();
            if rhs.is_empty() {
                return None;
            }
            let (t, _) = target(&lhs.to_lowercase())?;
            return Some(Ask::Callout {
                target: t,
                text: rhs.chars().take(80).collect(),
                number: None,
                rgb: None,
            });
        }
    }
    None
}

/// Parse `"sketch out the workflow to Settings"` or `"draw a flowchart: Login -> Dashboard -> Export"`.
fn parse_workflow(orig_first: &str) -> Option<Ask> {
    let stripped = strip_conversational_wrappers(orig_first);
    let clean_orig = stripped
        .trim_end_matches(['.', '!', '?'])
        .trim();
    let low = clean_orig.to_lowercase();
    let prefixes = [
        "sketch out the workflow",
        "sketch the workflow",
        "sketch a workflow",
        "sketch workflow",
        "draw out the workflow",
        "draw the workflow",
        "draw a workflow",
        "draw workflow",
        "map out the workflow",
        "map the workflow",
        "show me the workflow",
        "show the workflow",
        "sketch out a flowchart",
        "sketch a flowchart",
        "sketch flowchart",
        "draw a flowchart",
        "draw the flowchart",
        "draw flowchart",
        "sketch out the steps",
        "sketch the steps",
        "draw the steps",
    ];
    let pref = prefixes.iter().find(|p| {
        low.starts_with(*p)
            && low
                .as_bytes()
                .get(p.len())
                .is_none_or(|b| matches!(*b, b' ' | b':'))
    })?;
    let mut rest = clean_orig[pref.len()..].trim();
    // Strip trailing "on screen" / "on the screen" / "on my screen"
    for tail in [" on the screen", " on my screen", " on screen"] {
        if rest.to_lowercase().ends_with(tail) {
            rest = rest[..rest.len() - tail.len()].trim();
        }
    }
    if let Some(colon) = rest.find(':') {
        let head = rest[..colon].trim();
        let after = rest[colon + 1..].trim();
        let steps = parse_workflow_steps(after);
        if steps.len() >= 2 {
            let title = if head.is_empty() {
                "Workflow".to_string()
            } else {
                let hl = head.to_lowercase();
                let strip = strip_any(&hl, &["for", "to", "of", "about"]).unwrap_or(&hl);
                let cut = head.len() - strip.len();
                head[cut..].trim().to_string()
            };
            return Some(Ask::Workflow { title, steps, target_page: None, rgb: None });
        }
    }
    let explicit = parse_workflow_steps(rest);
    if explicit.len() >= 2 {
        return Some(Ask::Workflow {
            title: "Workflow".into(),
            steps: explicit,
            target_page: None,
            rgb: None,
        });
    }
    // Goal / page workflow: "sketch out the workflow to the billing page" / "for checkout"
    let rlow = rest.to_lowercase();
    let goal = strip_any(&rlow, &["to get to", "to reach", "to open", "to", "for", "of", "about"])
        .map(|s| rest[rest.len() - s.len()..].trim())
        .unwrap_or(rest);
    if goal.is_empty() {
        return None;
    }
    Some(Ask::Workflow {
        title: format!("Workflow: {}", goal.chars().take(40).collect::<String>()),
        steps: Vec::new(),
        target_page: Some(goal.to_string()),
        rgb: None,
    })
}

/// What `prompt` asks to have drawn. `None`: it is about something else.
pub fn parse(prompt: &str) -> Option<Ask> {
    let first = prompt.lines().next().unwrap_or("");
    let clean = strip_conversational_wrappers(first).to_lowercase();
    let low = clean.trim_end_matches(['.', '!', '?']).trim();

    if let Some(what) = strip_any(low, &["clear", "erase", "remove", "delete", "hide", "wipe"]) {
        let drawn = ["drawing", "drawings", "marks", "mark", "annotations", "annotation", "ink", "doodle", "doodles", "sketch", "workflow", "flowchart", "diagram", "text", "labels", "notes", "overlay", "canvas", "screen"];
        let shapes = ["circle", "circles", "ring", "arrow", "arrows", "highlight", "highlights", "underline", "stick figure", "stick figures"];
        let w = no_article(what);
        return (drawn.contains(&w) || shapes.contains(&w)).then_some(Ask::Clear);
    }
    if matches!(low, "stop drawing" | "clear screen drawings" | "clear the screen") {
        return Some(Ask::Clear);
    }

    if let Some(wf) = parse_workflow(first) {
        return Some(wf);
    }
    if let Some(co) = parse_callout(first) {
        return Some(co);
    }
    if let Some(tx) = parse_screen_text(first, low) {
        return Some(tx);
    }

    let mark = |mark: Mark, rest: &str, rgb: Option<Rgb>| -> Option<Ask> {
        let mut rest = rest.trim();
        let mut rgb = rgb;
        // "... in red", "... with a green box"
        if let Some((head, last)) = rest.rsplit_once(' ')
            && let Some(c) = colour(last)
            && let Some(h) = head.strip_suffix(" in")
        {
            (rest, rgb) = (h, Some(c));
        }
        let (on, every) = target(rest)?;
        Some(Ask::Mark { mark, on, from: None, every, rgb })
    };

    for (verb, m) in [("circle", Mark::Ring), ("underline", Mark::Underline), ("highlight", Mark::Highlight)] {
        if let Some(rest) = strip_any(low, &[verb]) {
            return mark(m, rest, None);
        }
    }
    if let Some(rest) = strip_any(low, &["point to", "point at", "point out", "show me where"]) {
        // "show me where i can ..." is a question, not a thing on the screen
        if !strip_any(rest, &["i", "you", "we", "to"]).is_some_and(|_| true) {
            return mark(Mark::Arrow, rest, None);
        }
        return None;
    }
    if let Some(rest) = strip_any(low, &["where is", "where's", "wheres", "find"])
        && (["button", "icon", "link", "tab", "menu", "field", "checkbox", "switch"].iter().any(|k| rest.ends_with(k))
            || rest.ends_with("on the screen")
            || rest.ends_with("on my screen"))
        && !low.starts_with("find files")
    {
        return mark(Mark::Arrow, rest, None);
    }

    let verb = ["draw", "sketch", "doodle", "paint me", "put"];
    let body = strip_any(low, &verb)?;
    let put = low.starts_with("put");
    let body = no_article(strip_any(body, &["me a picture of", "a picture of", "picture of"]).unwrap_or(body));

    // "a red circle around the price", "arrow from the menu to the cart"
    let words = words_of(body);
    let (rgb, shape_at) = match words.first().and_then(|w| colour(w)) {
        Some(c) => (Some(c), 1),
        None => (None, 0),
    };
    if let (Some(m), Some(link)) = (words.get(shape_at).and_then(|w| mark_named(w)), words.get(shape_at + 1)) {
        let rest = words[shape_at + 2..].join(" ");
        let around = ["around", "round", "on", "over", "under", "underneath", "below", "to", "at", "towards", "pointing"];
        if m == Mark::Arrow && *link == "from"
            && let Some((a, b)) = rest.split_once(" to ")
        {
            let (from, _) = target(a)?;
            let (on, every) = target(b)?;
            return Some(Ask::Mark { mark: m, on, from: Some(from), every, rgb });
        }
        let everywhere = matches!(rest.as_str(), "the screen" | "my screen" | "screen" | "");
        if around.contains(link) && !everywhere {
            let rest = strip_any(&rest, &["to", "at"]).unwrap_or(&rest);
            return mark(m, rest, rgb);
        }
    }
    if put {
        return None;
    }

    let mut subject = body.to_string();
    let mut paint = false;
    loop {
        let before = subject.len();
        for tail in ["in ms paint", "in microsoft paint", "in paint", "on paint", "using paint", "with paint"] {
            if let Some(h) = subject.strip_suffix(tail) {
                paint = true;
                subject = h.trim_end().to_string();
            }
        }
        for tail in ["on the screen", "on my screen", "on screen", "here", "on this"] {
            if let Some(h) = subject.strip_suffix(tail) {
                subject = h.trim_end().to_string();
            }
        }
        if subject.len() == before {
            break;
        }
    }
    (!subject.is_empty()).then_some(Ask::Draw { subject, paint })
}

fn pictures() -> &'static [(char, &'static str)] {
    static ALL: OnceLock<Vec<(char, &'static str)>> = OnceLock::new();
    ALL.get_or_init(|| {
        WORDS
            .lines()
            .filter_map(|l| {
                let (cp, name) = l.split_once(' ')?;
                Some((char::from_u32(u32::from_str_radix(cp, 16).ok()?)?, name))
            })
            .collect()
    })
}

/// Everyday words whose picture has another name, or where the plain word finds the wrong one.
const ALSO: &[(&str, &str)] = &[
    ("smiley", "\u{1F603}"), ("smiley face", "\u{1F603}"), ("happy face", "\u{1F603}"), ("smile", "\u{1F603}"), ("face", "\u{1F603}"),
    ("sad face", "\u{1F622}"), ("angry face", "\u{1F620}"), ("laughing face", "\u{1F602}"), ("wink", "\u{1F609}"), ("cool face", "\u{1F60E}"),
    ("sun", "\u{2600}"), ("sunshine", "\u{2600}"), ("star", "\u{2B50}"), ("shooting star", "\u{1F320}"), ("moon", "\u{1F319}"), ("full moon", "\u{1F315}"),
    ("heart", "\u{2764}"), ("love heart", "\u{2764}"), ("broken heart", "\u{1F494}"), ("snow", "\u{2744}"), ("lightning", "\u{26A1}"), ("lightning bolt", "\u{26A1}"),
    ("rain", "\u{1F327}"), ("storm", "\u{26C8}"), ("cloud", "\u{2601}"), ("wave", "\u{1F30A}"), ("ocean", "\u{1F30A}"), ("sea", "\u{1F30A}"), ("water", "\u{1F4A7}"),
    ("tree", "\u{1F333}"), ("pine tree", "\u{1F332}"), ("pine", "\u{1F332}"), ("flower", "\u{1F33C}"), ("rose", "\u{1F339}"), ("tulip", "\u{1F337}"), ("leaf", "\u{1F343}"), ("grass", "\u{1F33F}"), ("plant", "\u{1FAB4}"),
    ("house", "\u{1F3E0}"), ("home", "\u{1F3E0}"), ("building", "\u{1F3E2}"), ("castle", "\u{1F3F0}"), ("city", "\u{1F3D9}"), ("church", "\u{26EA}"), ("tent", "\u{26FA}"),
    ("car", "\u{1F697}"), ("truck", "\u{1F69A}"), ("bus", "\u{1F68C}"), ("police car", "\u{1F693}"), ("race car", "\u{1F3CE}"), ("bike", "\u{1F6B2}"), ("motorbike", "\u{1F3CD}"), ("motorcycle", "\u{1F3CD}"),
    ("boat", "\u{26F5}"), ("sailboat", "\u{26F5}"), ("ship", "\u{1F6A2}"), ("plane", "\u{2708}"), ("airplane", "\u{2708}"), ("jet", "\u{2708}"), ("train", "\u{1F682}"), ("helicopter", "\u{1F681}"), ("ufo", "\u{1F6F8}"), ("spaceship", "\u{1F680}"),
    ("person", "\u{1F9CD}"), ("man", "\u{1F468}"), ("woman", "\u{1F469}"), ("boy", "\u{1F466}"), ("girl", "\u{1F467}"), ("baby", "\u{1F476}"), ("wizard", "\u{1F9D9}"), ("witch", "\u{1F9D9}"), ("ninja", "\u{1F977}"), ("zombie", "\u{1F9DF}"),
    ("cat", "\u{1F408}"), ("kitten", "\u{1F431}"), ("kitty", "\u{1F431}"), ("dog", "\u{1F415}"), ("puppy", "\u{1F436}"), ("bunny", "\u{1F430}"), ("rabbit", "\u{1F407}"), ("bear", "\u{1F43B}"), ("polar bear", "\u{1F43B}"), ("teddy bear", "\u{1F9F8}"), ("lion", "\u{1F981}"), ("wolf", "\u{1F43A}"), ("fox", "\u{1F98A}"), ("pig", "\u{1F416}"), ("cow", "\u{1F404}"), ("mouse", "\u{1F401}"), ("monkey", "\u{1F412}"), ("dinosaur", "\u{1F996}"), ("dino", "\u{1F996}"), ("t rex", "\u{1F996}"), ("t-rex", "\u{1F996}"), ("fish", "\u{1F41F}"), ("whale", "\u{1F40B}"), ("bug", "\u{1F41B}"), ("bee", "\u{1F41D}"), ("spider", "\u{1F577}"), ("dragon", "\u{1F409}"), ("horse", "\u{1F40E}"), ("chicken", "\u{1F414}"), ("bird", "\u{1F426}"), ("moose", "\u{1FACE}"),
    ("burger", "\u{1F354}"), ("cheeseburger", "\u{1F354}"), ("fries", "\u{1F35F}"), ("pizza", "\u{1F355}"), ("coffee", "\u{2615}"), ("cake", "\u{1F382}"), ("ice cream", "\u{1F366}"), ("donut", "\u{1F369}"), ("beer", "\u{1F37A}"), ("wine", "\u{1F377}"), ("egg", "\u{1F95A}"), ("apple", "\u{1F34E}"), ("taco", "\u{1F32E}"), ("food", "\u{1F354}"),
    ("ball", "\u{26BD}"), ("soccer ball", "\u{26BD}"), ("football", "\u{1F3C8}"), ("basketball", "\u{1F3C0}"), ("baseball", "\u{26BE}"), ("sword", "\u{1F5E1}"), ("swords", "\u{2694}"), ("gun", "\u{1F52B}"), ("bomb", "\u{1F4A3}"), ("explosion", "\u{1F4A5}"), ("fire", "\u{1F525}"), ("trophy", "\u{1F3C6}"), ("crown", "\u{1F451}"), ("gift", "\u{1F381}"), ("present", "\u{1F381}"), ("balloon", "\u{1F388}"), ("snowman", "\u{26C4}"), ("robot", "\u{1F916}"), ("ghost", "\u{1F47B}"), ("alien", "\u{1F47D}"), ("skull", "\u{1F480}"), ("poop", "\u{1F4A9}"), ("poo", "\u{1F4A9}"),
    ("computer", "\u{1F4BB}"), ("laptop", "\u{1F4BB}"), ("phone", "\u{1F4F1}"), ("tv", "\u{1F4FA}"), ("camera", "\u{1F4F7}"), ("book", "\u{1F4D6}"), ("pencil", "\u{270F}"), ("pen", "\u{1F58A}"), ("lightbulb", "\u{1F4A1}"), ("light bulb", "\u{1F4A1}"), ("key", "\u{1F511}"), ("lock", "\u{1F512}"), ("money", "\u{1F4B0}"), ("clock", "\u{23F0}"), ("eye", "\u{1F441}"), ("eyes", "\u{1F440}"), ("hand", "\u{270B}"), ("thumbs up", "\u{1F44D}"), ("thumbs down", "\u{1F44E}"), ("check mark", "\u{2705}"), ("checkmark", "\u{2705}"), ("guitar", "\u{1F3B8}"), ("earth", "\u{1F30E}"), ("world", "\u{1F30E}"), ("planet", "\u{1FA90}"), ("saturn", "\u{1FA90}"), ("rainbow", "\u{1F308}"), ("umbrella", "\u{2602}"), ("christmas tree", "\u{1F384}"), ("santa", "\u{1F385}"), ("chair", "\u{1FA91}"), ("bed", "\u{1F6CF}"), ("mountain", "\u{26F0}"), ("mountains", "\u{1F3D4}"), ("volcano", "\u{1F30B}"), ("island", "\u{1F3DD}"), ("beach", "\u{1F3D6}"),
];

fn singular(w: &str) -> Option<&str> {
    if let Some(s) = w.strip_suffix("es")
        && (s.ends_with("sh") || s.ends_with("ch") || s.ends_with('x') || s.ends_with("ss"))
    {
        return Some(s);
    }
    w.strip_suffix('s').filter(|s| s.len() > 2 && !s.ends_with('s'))
}

/// The picture that shows `name` ("cat", "hot air balloon"). `None`: there is none.
pub fn glyph_for(name: &str) -> Option<char> {
    let name = name.trim();
    let one = {
        let mut words: Vec<&str> = words_of(name);
        words.pop().and_then(singular).map(|last| words.into_iter().chain([last]).collect::<Vec<_>>().join(" "))
    };
    let exact = |name: &str| -> Option<char> {
        let also = ALSO.iter().find(|(n, _)| *n == name).and_then(|(_, c)| c.chars().next());
        also.or_else(|| pictures().iter().find(|(_, n)| *n == name).map(|(c, _)| *c))
    };
    // "stars" is the star, not the first picture with stars in its name
    if let Some(c) = exact(name).or_else(|| exact(one.as_deref()?)) {
        return Some(c);
    }
    let find = |name: &str| -> Option<char> {
        if name.is_empty() {
            return None;
        }
        let want = words_of(name);
        pictures()
            .iter()
            .filter_map(|(c, full)| {
                let have: Vec<&str> = full.split([' ', '-']).collect();
                if !want.iter().all(|w| have.contains(w)) {
                    return None;
                }
                // fewest other words, the one that ends in it first ("red apple" over "apple tree")
                let ends = have.last() == want.last() || have.last() == Some(&"face");
                Some(((have.len() - want.len()) * 2 + usize::from(!ends), *c))
            })
            .filter(|(cost, _)| *cost <= 5)
            .min_by_key(|(cost, _)| *cost)
            .map(|(_, c)| c)
    };
    find(name).or_else(|| find(one.as_deref()?))
}

fn count_word(w: &str) -> Option<usize> {
    Some(match w {
        "one" | "1" => 1,
        "two" | "2" | "couple" => 2,
        "three" | "3" | "few" => 3,
        "four" | "4" => 4,
        "five" | "5" => 5,
        "six" | "6" | "bunch" | "many" => 6,
        _ => return None,
    })
}

/// Hand-drawn vector stick figure (1.0 unit tall) with expressive poses, drawn stroke-by-stroke.
pub fn stick_figure_sketch(pose: &str, rgb: Rgb) -> Sketch {
    let p = pose.to_ascii_lowercase();
    let head_cx = if p.contains("run") { 0.56 } else { 0.5 };
    let head_cy = 0.16;
    let head_r = 0.13;
    let head: Vec<(f32, f32)> = (0..=48)
        .map(|i| {
            let a = -std::f32::consts::FRAC_PI_2 + std::f32::consts::TAU * i as f32 / 48.0;
            (head_cx + head_r * a.cos(), head_cy + head_r * a.sin())
        })
        .collect();
    // Friendly face: eyes + smile
    let left_eye = vec![(head_cx - 0.045, head_cy - 0.025), (head_cx - 0.045, head_cy - 0.015)];
    let right_eye = vec![(head_cx + 0.045, head_cy - 0.025), (head_cx + 0.045, head_cy - 0.015)];
    let smile: Vec<(f32, f32)> = (0..=12)
        .map(|i| {
            let t = i as f32 / 12.0;
            let a = 0.25 * std::f32::consts::PI + t * 0.5 * std::f32::consts::PI;
            (head_cx + 0.065 * a.cos(), head_cy + 0.01 + 0.055 * a.sin())
        })
        .collect();

    let mut lines: Vec<Vec<(f32, f32)>> = vec![head, left_eye, right_eye, smile];
    let mut max_x = 0.95f32;
    if p.contains("wav") {
        // Waving stick figure: right arm raised waving + motion arcs
        lines.push(vec![(0.5, 0.29), (0.5, 0.64)]); // torso
        lines.push(vec![(0.5, 0.37), (0.28, 0.52)]); // left arm
        lines.push(vec![(0.5, 0.37), (0.68, 0.26), (0.76, 0.12)]); // waving arm
        lines.push(vec![(0.5, 0.64), (0.34, 0.98)]); // left leg
        lines.push(vec![(0.5, 0.64), (0.66, 0.98)]); // right leg
        lines.push(vec![(0.81, 0.08), (0.85, 0.13), (0.82, 0.18)]); // wave arc 1
        lines.push(vec![(0.86, 0.05), (0.91, 0.13), (0.87, 0.21)]); // wave arc 2
    } else if p.contains("run") {
        // Running stick figure leaning forward + speed lines
        lines.push(vec![(0.56, 0.29), (0.46, 0.62)]); // leaning torso
        lines.push(vec![(0.53, 0.38), (0.74, 0.34), (0.84, 0.44)]); // front arm
        lines.push(vec![(0.53, 0.38), (0.32, 0.46), (0.22, 0.38)]); // back arm
        lines.push(vec![(0.46, 0.62), (0.66, 0.74), (0.74, 0.96)]); // front leg
        lines.push(vec![(0.46, 0.62), (0.30, 0.78), (0.16, 0.88)]); // back leg
        lines.push(vec![(0.06, 0.30), (0.24, 0.30)]); // speed line 1
        lines.push(vec![(0.02, 0.50), (0.20, 0.50)]); // speed line 2
        lines.push(vec![(0.08, 0.70), (0.22, 0.70)]); // speed line 3
    } else if p.contains("jump") || p.contains("happy") || p.contains("celebrat") || p.contains("cheer") {
        // Celebrating / jumping stick figure
        lines.push(vec![(0.5, 0.29), (0.5, 0.62)]); // torso
        lines.push(vec![(0.5, 0.38), (0.24, 0.14)]); // left arm up
        lines.push(vec![(0.5, 0.38), (0.76, 0.14)]); // right arm up
        lines.push(vec![(0.5, 0.62), (0.26, 0.86), (0.20, 0.96)]); // left leg out
        lines.push(vec![(0.5, 0.62), (0.74, 0.86), (0.80, 0.96)]); // right leg out
        lines.push(vec![(0.18, 0.06), (0.22, 0.10)]); // spark left
        lines.push(vec![(0.82, 0.06), (0.78, 0.10)]); // spark right
    } else if p.contains("point") {
        // Pointing stick figure
        lines.push(vec![(0.5, 0.29), (0.5, 0.64)]);
        lines.push(vec![(0.5, 0.38), (0.30, 0.56)]);
        lines.push(vec![(0.5, 0.38), (0.94, 0.36)]); // pointing arm
        lines.push(vec![(0.88, 0.32), (0.96, 0.36), (0.88, 0.40)]); // finger/arrow hint
        lines.push(vec![(0.5, 0.64), (0.34, 0.98)]);
        lines.push(vec![(0.5, 0.64), (0.66, 0.98)]);
        max_x = 1.02;
    } else if p.contains("think") {
        // Thinking stick figure with hand on chin + thought dots
        lines.push(vec![(0.5, 0.29), (0.5, 0.64)]);
        lines.push(vec![(0.5, 0.38), (0.30, 0.54), (0.44, 0.54)]); // arm on hip
        lines.push(vec![(0.5, 0.38), (0.66, 0.44), (0.58, 0.26)]); // hand to chin
        lines.push(vec![(0.5, 0.64), (0.35, 0.98)]);
        lines.push(vec![(0.5, 0.64), (0.65, 0.98)]);
        lines.push(vec![(0.72, 0.16), (0.74, 0.16)]);
        lines.push(vec![(0.80, 0.10), (0.83, 0.10)]);
        lines.push(vec![(0.90, 0.04), (0.94, 0.04)]);
    } else if p.contains("danc") {
        // Dancing stick figure
        lines.push(vec![(0.5, 0.29), (0.46, 0.62)]);
        lines.push(vec![(0.49, 0.38), (0.28, 0.30), (0.20, 0.16)]);
        lines.push(vec![(0.49, 0.38), (0.70, 0.44), (0.82, 0.32)]);
        lines.push(vec![(0.46, 0.62), (0.32, 0.78), (0.24, 0.96)]);
        lines.push(vec![(0.46, 0.62), (0.64, 0.74), (0.76, 0.94)]);
    } else if p.contains("sword") || p.contains("fight") {
        // Sword-wielding stick figure
        lines.push(vec![(0.5, 0.29), (0.5, 0.64)]);
        lines.push(vec![(0.5, 0.38), (0.26, 0.46)]);
        lines.push(vec![(0.5, 0.38), (0.76, 0.42)]);
        lines.push(vec![(0.74, 0.36), (0.78, 0.48)]); // hilt guard
        lines.push(vec![(0.76, 0.42), (1.06, 0.16)]); // blade
        lines.push(vec![(0.5, 0.64), (0.30, 0.98)]);
        lines.push(vec![(0.5, 0.64), (0.70, 0.98)]);
        max_x = 1.1;
    } else {
        // Classic friendly standing stick figure
        lines.push(vec![(0.5, 0.29), (0.5, 0.64)]); // torso
        lines.push(vec![(0.5, 0.37), (0.26, 0.54)]); // left arm
        lines.push(vec![(0.5, 0.37), (0.74, 0.54)]); // right arm
        lines.push(vec![(0.5, 0.64), (0.32, 0.98)]); // left leg
        lines.push(vec![(0.5, 0.64), (0.68, 0.98)]); // right leg
    }
    Sketch {
        parts: vec![Part { lines, rgba: [rgb.0, rgb.1, rgb.2, 255], pen: Some(0.038) }],
        size: (max_x, 1.0),
    }
}

/// Shapes drawn as lines, 1 unit tall.
fn shape(name: &str, rgb: Rgb) -> Option<Sketch> {
    let low = name.trim().to_ascii_lowercase();
    if low.contains("stick figure")
        || low.contains("stickfigure")
        || low.contains("stick man")
        || low.contains("stickman")
        || low.contains("stick person")
        || low.contains("stick guy")
    {
        return Some(stick_figure_sketch(&low, rgb));
    }
    let turn = |n: usize, from: f32, r: &dyn Fn(usize) -> f32| -> Vec<(f32, f32)> {
        (0..=n)
            .map(|i| {
                let a = from + std::f32::consts::TAU * (i % n) as f32 / n as f32;
                (0.5 + r(i % n) * a.cos(), 0.5 + r(i % n) * a.sin())
            })
            .collect()
    };
    let up = -std::f32::consts::FRAC_PI_2;
    let half = |_: usize| 0.5;
    let (lines, size) = match low.as_str() {
        "circle" | "ring" => (vec![turn(72, up, &half)], (1.0, 1.0)),
        "oval" | "ellipse" => (vec![turn(72, up, &half).iter().map(|p| (p.0 * 1.6, p.1)).collect()], (1.6, 1.0)),
        "square" | "box" => (vec![vec![(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)]], (1.0, 1.0)),
        "rectangle" => (vec![vec![(0.0, 0.0), (1.6, 0.0), (1.6, 1.0), (0.0, 1.0), (0.0, 0.0)]], (1.6, 1.0)),
        "triangle" => (vec![turn(3, up, &half)], (1.0, 1.0)),
        "diamond" => (vec![turn(4, up, &half)], (1.0, 1.0)),
        "pentagon" => (vec![turn(5, up, &half)], (1.0, 1.0)),
        "hexagon" => (vec![turn(6, 0.0, &half)], (1.0, 1.0)),
        "octagon" => (vec![turn(8, up / 4.0, &half)], (1.0, 1.0)),
        "line" => (vec![vec![(0.0, 0.0), (3.0, 0.0)]], (3.0, 0.1)),
        "arrow" => (vec![vec![(0.0, 0.3), (2.4, 0.3)], vec![(2.05, 0.0), (2.4, 0.3), (2.05, 0.6)]], (2.4, 0.6)),
        "cross" | "x" => (vec![vec![(0.0, 0.0), (1.0, 1.0)], vec![(1.0, 0.0), (0.0, 1.0)]], (1.0, 1.0)),
        "check" | "checkmark" | "check mark" => (vec![vec![(0.1, 0.55), (0.42, 0.88), (0.95, 0.15)]], (1.0, 1.0)),
        "speech bubble" | "chat bubble" => (
            vec![vec![
                (0.15, 0.08), (1.35, 0.08), (1.45, 0.18), (1.45, 0.66), (1.35, 0.76),
                (0.55, 0.76), (0.28, 0.96), (0.34, 0.76), (0.15, 0.76), (0.05, 0.66),
                (0.05, 0.18), (0.15, 0.08),
            ]],
            (1.5, 1.0),
        ),
        "bar chart" | "chart" | "graph" => (
            vec![
                vec![(0.05, 0.05), (0.05, 0.95), (1.35, 0.95)], // axes
                vec![(0.20, 0.95), (0.20, 0.60), (0.42, 0.60), (0.42, 0.95)],
                vec![(0.56, 0.95), (0.56, 0.35), (0.78, 0.35), (0.78, 0.95)],
                vec![(0.92, 0.95), (0.92, 0.15), (1.14, 0.15), (1.14, 0.95)],
            ],
            (1.4, 1.0),
        ),
        "sine wave" | "wave graph" => {
            let l: Vec<(f32, f32)> = (0..=80)
                .map(|i| {
                    let t = i as f32 / 80.0;
                    (t * 2.0, 0.5 - 0.42 * (t * 2.0 * std::f32::consts::TAU).sin())
                })
                .collect();
            (vec![vec![(0.0, 0.5), (2.0, 0.5)], l], (2.0, 1.0))
        }
        "cube" => (
            vec![
                vec![(0.05, 0.30), (0.72, 0.30), (0.72, 0.95), (0.05, 0.95), (0.05, 0.30)],
                vec![(0.05, 0.30), (0.30, 0.06), (0.97, 0.06), (0.72, 0.30)],
                vec![(0.97, 0.06), (0.97, 0.71), (0.72, 0.95)],
            ],
            (1.02, 1.0),
        ),
        "wireframe" | "browser" => (
            vec![
                vec![(0.0, 0.0), (1.6, 0.0), (1.6, 1.0), (0.0, 1.0), (0.0, 0.0)],
                vec![(0.0, 0.20), (1.6, 0.20)],
                vec![(0.10, 0.32), (0.50, 0.32), (0.50, 0.88), (0.10, 0.88), (0.10, 0.32)],
                vec![(0.62, 0.32), (1.48, 0.32), (1.48, 0.56), (0.62, 0.56), (0.62, 0.32)],
                vec![(0.62, 0.66), (1.48, 0.66), (1.48, 0.88), (0.62, 0.88), (0.62, 0.66)],
            ],
            (1.6, 1.0),
        ),
        "spiral" => {
            let l = (0..=160).map(|i| {
                let t = i as f32 / 160.0;
                let a = t * 4.0 * std::f32::consts::TAU;
                (0.5 + 0.5 * t * a.cos(), 0.5 + 0.5 * t * a.sin())
            });
            (vec![l.collect()], (1.0, 1.0))
        }
        _ => return None,
    };
    Some(Sketch { parts: vec![Part { lines, rgba: [rgb.0, rgb.1, rgb.2, 255], pen: Some(0.035) }], size })
}

/// Build an animated `Scene` from compact model-emitted vector JSON:
/// `{"strokes":[{"color":"cyan","lines":[[[10,10],[90,90]]]}]}` (coords in 0..100).
pub fn scene_from_vector_json(raw: &str) -> Option<Scene> {
    let start = raw.find('{')?;
    let end = raw.rfind('}')?;
    let v: serde_json::Value = serde_json::from_str(&raw[start..=end]).ok()?;
    let arr = v.get("strokes")?.as_array()?;
    let mut parts: Vec<Part> = Vec::new();
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for st in arr.iter().take(24) {
        let rgb = st
            .get("color")
            .and_then(|c| c.as_str())
            .and_then(|c| colour(&c.to_ascii_lowercase()))
            .unwrap_or((56, 189, 248));
        let pen = st.get("width").and_then(|w| w.as_f64()).map_or(0.032, |w| (w as f32 / 100.0).clamp(0.015, 0.08));
        let Some(raw_lines) = st.get("lines").and_then(|l| l.as_array()) else { continue };
        let mut lines: Vec<Vec<(f32, f32)>> = Vec::new();
        for rl in raw_lines.iter().take(32) {
            let Some(pts) = rl.as_array() else { continue };
            let line: Vec<(f32, f32)> = pts
                .iter()
                .filter_map(|p| {
                    let a = p.as_array()?;
                    let x = a.first()?.as_f64()? as f32 / 100.0;
                    let y = a.get(1)?.as_f64()? as f32 / 100.0;
                    if x.is_finite() && y.is_finite() {
                        Some((x.clamp(-0.5, 2.0), y.clamp(-0.5, 2.0)))
                    } else {
                        None
                    }
                })
                .collect();
            if line.len() >= 2 {
                for &(x, y) in &line {
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                }
                lines.push(line);
            }
        }
        if !lines.is_empty() {
            parts.push(Part { lines, rgba: [rgb.0, rgb.1, rgb.2, 255], pen: Some(pen) });
        }
    }
    if parts.is_empty() || !min_x.is_finite() {
        return None;
    }
    let w = (max_x - min_x).max(0.1);
    let h = (max_y - min_y).max(0.1);
    let scale = 1.0 / h;
    for part in &mut parts {
        for line in &mut part.lines {
            for pt in line {
                pt.0 = (pt.0 - min_x) * scale;
                pt.1 = (pt.1 - min_y) * scale;
            }
        }
    }
    let size = (w * scale, 1.0);
    Some(Scene { items: vec![Sketch { parts, size }], size })
}

/// One thing of a scene, as said: "three small red apples" -> 3, 0.6, red, "apples".
#[derive(Clone, Debug, PartialEq)]
pub struct Thing {
    pub name: String,
    pub count: usize,
    pub scale: f32,
    pub rgb: Option<Rgb>,
    /// It sits on the thing before it ("a cat on a horse": the cat, then the horse with this set
    /// false; the cat rides).
    pub rides: bool,
}

/// The things a subject names, in the order said.
pub fn things(subject: &str) -> Vec<Thing> {
    let mut text = format!(" {} ", subject.trim());
    for (join, mark) in [
        (" riding on ", " ^ "), (" riding ", " ^ "), (" on top of ", " ^ "), (" sitting on ", " ^ "), (" standing on ", " ^ "),
        (" on ", " ^ "), (" and ", " , "), (" with ", " , "), (" next to ", " , "), (" beside ", " , "), (" in front of ", " , "),
        (" near ", " , "), (" by ", " , "), (" under ", " , "), (" behind ", " , "), (" chasing ", " , "), (" eating ", " , "),
        (" holding ", " , "), (" playing ", " , "), (" looking at ", " , "), (" plus ", " , "), (" in ", " , "), (" flying over ", " , "), (" over ", " , "),
    ] {
        text = text.replace(join, mark);
    }
    let text = text.replace(',', " , ");
    let mut out: Vec<Thing> = Vec::new();
    let mut rides = false;
    let mut part: Vec<&str> = Vec::new();
    let mut close = |part: &mut Vec<&str>, rides_next: bool, rides: &mut bool| {
        let mut thing = Thing { name: String::new(), count: 1, scale: 1.0, rgb: None, rides: rides_next };
        let mut name = Vec::new();
        for w in part.drain(..) {
            match w {
                "a" | "an" | "the" | "some" | "of" | "my" | "his" | "her" | "its" | "nice" | "cute" | "cool" | "pretty" | "happy" | "picture" => {
                    if w == "happy" { name.push(w) }
                }
                "big" | "large" | "giant" | "huge" => thing.scale = 1.35,
                "small" | "little" | "tiny" | "mini" => thing.scale = 0.6,
                _ => {
                    if name.is_empty() && let Some(n) = count_word(w) {
                        thing.count = n;
                    } else if name.is_empty() && let Some(c) = colour(w) {
                        thing.rgb = Some(c);
                    } else {
                        name.push(w);
                    }
                }
            }
        }
        thing.name = name.join(" ");
        if !thing.name.is_empty() {
            out.push(thing);
        }
        *rides = false;
    };
    for w in text.split_whitespace() {
        match w {
            "," => close(&mut part, false, &mut rides),
            "^" => close(&mut part, true, &mut rides),
            _ => part.push(w),
        }
    }
    close(&mut part, false, &mut rides);
    out.truncate(6);
    out
}

/// Things that belong above the others.
fn in_the_sky(name: &str) -> bool {
    let last = words_of(name).last().copied().unwrap_or("");
    matches!(
        last.strip_suffix('s').unwrap_or(last),
        "sun" | "moon" | "star" | "cloud" | "rainbow" | "airplane" | "plane" | "jet" | "bird" | "balloon" | "ufo" | "helicopter" | "kite" | "comet" | "planet" | "butterfly" | "rain" | "lightning" | "eagle" | "bat" | "rocket"
    )
}

/// The words of `draw the word "hello"` / `draw "hello"`.
fn lettering(subject: &str) -> Option<String> {
    let s = subject.trim();
    let quoted = s.strip_prefix(['"', '\u{201C}']).and_then(|r| r.strip_suffix(['"', '\u{201D}']));
    let said = strip_any(s, &["the word", "the words", "word", "words", "the letters", "the letter", "letter", "the number", "number", "the text", "text"]);
    let w = quoted.or(said)?.trim_matches(['"', '\u{201C}', '\u{201D}']).trim();
    (!w.is_empty()).then(|| w.chars().take(40).collect())
}

/// One picture of a scene: a sketch in the scene's units, and when its first stroke is due.
#[derive(Clone, Debug)]
pub struct Scene {
    pub items: Vec<Sketch>,
    pub size: (f32, f32),
}

const PEN: Rgb = (239, 68, 68);

/// The scene for `subject`; the names no picture was found for come back as the error.
pub fn scene(subject: &str) -> Result<Scene, Vec<String>> {
    if let Some(text) = lettering(subject) {
        let s = ink::words(&text, (59, 130, 246)).ok_or_else(|| vec![text.clone()])?.scaled_to_height(0.5);
        return Ok(Scene { size: s.size, items: vec![s] });
    }
    let mut found: Vec<(Thing, Sketch)> = Vec::new();
    let mut missing = Vec::new();
    // the whole subject may be one picture's name ("horse and buggy", "fork and knife")
    let list = match glyph_for(subject) {
        Some(_) => vec![Thing { name: subject.trim().to_string(), count: 1, scale: 1.0, rgb: None, rides: false }],
        None => things(subject),
    };
    for t in list {
        let sketch = shape(&t.name, t.rgb.unwrap_or(PEN)).or_else(|| {
            let s = ink::picture(glyph_for(&t.name)?)?;
            Some(match t.rgb {
                Some(c) => s.tinted(c),
                None => s,
            })
        });
        match sketch {
            Some(s) => found.push((t, s)),
            None => missing.push(t.name),
        }
    }
    if found.is_empty() || !missing.is_empty() {
        return Err(if missing.is_empty() { vec![subject.to_string()] } else { missing });
    }
    Ok(lay_out(found))
}

/// A subject with no picture that may only be unfinished: it ends in a word that joins, counts or
/// colours what comes next ("a cat next to a red"), or in the start of a picture's name ("an eleph").
pub fn half_typed(subject: &str) -> bool {
    let low = subject.to_lowercase();
    let Some(last) = low.split(|c: char| !c.is_alphanumeric()).rfind(|w| !w.is_empty()) else {
        return true;
    };
    const JOINS: &[&str] = &[
        "a", "an", "the", "and", "with", "next", "to", "on", "in", "of", "under", "above", "over", "beside", "by", "near", "at",
        "behind", "between", "front", "big", "small", "little", "huge", "tiny", "riding", "wearing", "holding", "some", "my",
    ];
    JOINS.iter().any(|j| j.starts_with(last))
        || last.parse::<u32>().is_ok()
        || colour(last).is_some()
        || pictures().iter().any(|(_, names)| names.split(|c: char| !c.is_alphanumeric()).any(|w| w.len() > last.len() && w.to_lowercase().starts_with(last)))
}

/// "cat" as it is said back: "a cat", "an owl", "3 stars", "the sun".
pub fn with_article(subject: &str) -> String {
    let first = subject.split_whitespace().next().unwrap_or("").to_lowercase();
    let last_of_first = subject.split([',', ' ']).next().unwrap_or("");
    let said = ["a", "an", "the", "my", "your", "some", "two", "three", "four", "five", "six"].contains(&first.as_str())
        || first.chars().next().is_none_or(|c| c.is_ascii_digit() || c == '"')
        || (last_of_first.ends_with('s') && !last_of_first.ends_with("ss") && !["bus", "octopus", "cactus", "compass"].contains(&first.as_str()));
    if said {
        return subject.to_string();
    }
    let an = first.starts_with(['a', 'e', 'i', 'o']) || first.starts_with("um");
    format!("{} {subject}", if an { "an" } else { "a" })
}

/// The scene of the given pictures side by side (what the model chose for a subject).
pub fn scene_of(glyphs: &str) -> Option<Scene> {
    let found: Vec<(Thing, Sketch)> = glyphs
        .chars()
        .filter(|c| pictures().iter().any(|(p, _)| p == c))
        .take(4)
        .filter_map(|c| {
            let name = pictures().iter().find(|(p, _)| *p == c)?.1.to_string();
            Some((Thing { name, count: 1, scale: 1.0, rgb: None, rides: false }, ink::picture(c)?))
        })
        .collect();
    (!found.is_empty()).then(|| lay_out(found))
}

/// Ground things stand on one line, sky things float above it, a rider sits on what it rides.
fn lay_out(found: Vec<(Thing, Sketch)>) -> Scene {
    let alone = found.len() == 1;
    let any_ground = found.iter().any(|(t, _)| !in_the_sky(&t.name));
    let mut items: Vec<Sketch> = Vec::new();
    let (mut ground_x, mut sky_x) = (0.0f32, 0.15f32);
    let floor = 1.35f32; // room above for a big thing; trimmed below
    let mut rider: Vec<Sketch> = Vec::new();
    let mut up: Vec<usize> = Vec::new(); // which of `items` are in the sky
    for (t, s) in found {
        let sky = !alone && any_ground && in_the_sky(&t.name) && !t.rides;
        for _ in 0..t.count {
            let h = t.scale * if sky { 0.42 } else { 1.0 };
            let one = s.clone().scaled(h);
            if t.rides {
                rider.push(one.scaled(0.7));
            } else if sky {
                let w = one.size.0;
                up.push(items.len());
                items.push(one.moved(sky_x, -0.32));
                sky_x += w + 0.35;
            } else {
                let (w, hh) = one.size;
                let top = floor - hh;
                for r in rider.drain(..) {
                    let (rw, rh) = r.size;
                    items.push(r.moved(ground_x + (w - rw) / 2.0, top - rh * 0.72));
                }
                items.push(one.moved(ground_x, top));
                ground_x += w + 0.12;
            }
        }
    }
    items.extend(rider.into_iter().map(|r| r.moved(0.0, 0.0)));
    // a sky wider than what stands under it: the ground goes to its middle
    let under = ((sky_x - 0.35 + 0.15) - (ground_x - 0.12)) / 2.0;
    if !up.is_empty() && under > 0.0 {
        items = items.into_iter().enumerate().map(|(i, s)| if up.contains(&i) { s } else { s.moved(under, 0.0) }).collect();
    }
    // trim to what is there
    let (mut l, mut t, mut r, mut b) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for &(x, y) in items.iter().flat_map(|s| s.parts.iter().flat_map(|p| p.lines.iter().flatten())) {
        (l, t, r, b) = (l.min(x), t.min(y), r.max(x), b.max(y));
    }
    let items = items.into_iter().map(|s| s.moved(-l, -t)).collect();
    Scene { items, size: (r - l, b - t) }
}

impl Scene {
    /// Pixels a unit and the top-left corner that put the scene in the middle of `area`, at most
    /// `share` of it either way.
    pub fn fit(&self, area: Rect, share: f32) -> (f32, (f32, f32)) {
        let (w, h) = (area.w() as f32, area.h() as f32);
        let k = (w * share / self.size.0.max(1e-3)).min(h * share / self.size.1.max(1e-3));
        let at = (
            area.l as f32 + (w - self.size.0 * k) / 2.0,
            area.t as f32 + (h - self.size.1 * k) / 2.0,
        );
        (k, at)
    }

    /// Milliseconds until the last picture is finished.
    pub fn takes_ms(&self) -> f32 {
        ink::DRAW_MS + 60.0 + ink::NEXT_MS * self.items.len().saturating_sub(1) as f32
    }

    /// Draw every picture as far as it is `ms` after the first stroke.
    pub fn draw(&self, pm: &mut tiny_skia::PixmapMut<'_>, look: ink::Look) {
        for (i, s) in self.items.iter().enumerate() {
            let ms = look.ms - ink::NEXT_MS * i as f32;
            if ms > 0.0 {
                ink::draw(pm, s, ink::Look { ms, ..look });
            }
        }
    }

    /// The finished scene on white, as a PNG file in Pictures > Clippy Clappy.
    pub fn save(&self, name: &str) -> Result<PathBuf, String> {
        let (w, h) = (1200i32, 900i32);
        let mut img = Image::new(w as u32, h as u32);
        img.px.fill(255);
        let (k, at) = self.fit(Rect::new(0, 0, w, h), 0.8);
        let mut pm = tiny_skia::PixmapMut::from_bytes(&mut img.px, w as u32, h as u32).ok_or("no picture")?;
        self.draw(&mut pm, ink::Look { k, at, ms: f32::MAX, alpha: 1.0, bgra: true });
        let base = std::env::var_os("USERPROFILE").map(PathBuf::from).ok_or("no user folder")?;
        let dir = base.join("Pictures").join("Clippy Clappy");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let stem: String = name.chars().map(|c| if c.is_alphanumeric() || c == ' ' { c } else { ' ' }).take(40).collect();
        let stem = stem.split_whitespace().collect::<Vec<_>>().join(" ");
        let path = (1..1000)
            .map(|n| dir.join(if n == 1 { format!("{stem}.png") } else { format!("{stem} {n}.png") }))
            .find(|p| !p.exists())
            .ok_or("no free name")?;
        std::fs::write(&path, WicEncoder::new()?.encode_png(&img)?).map_err(|e| e.to_string())?;
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(s: &str) -> Target {
        Target::Named(s.into())
    }

    fn mark(p: &str) -> (Mark, Target, bool, Option<Rgb>) {
        match parse(p) {
            Some(Ask::Mark { mark, on, every, rgb, .. }) => (mark, on, every, rgb),
            other => panic!("{p:?} -> {other:?}"),
        }
    }

    #[test]
    fn marks_are_understood_however_they_are_asked_for() {
        assert_eq!(mark("circle the save button"), (Mark::Ring, named("save button"), false, None));
        assert_eq!(mark("Can you circle this please?"), (Mark::Ring, Target::This, false, None));
        assert_eq!(mark("draw a red circle around the price"), (Mark::Ring, named("price"), false, colour("red")));
        assert_eq!(mark("put a green box around Sign in"), (Mark::Box, named("sign in"), false, colour("green")));
        assert_eq!(mark("draw an arrow pointing to the cart"), (Mark::Arrow, named("cart"), false, None));
        assert_eq!(mark("underline the title in blue"), (Mark::Underline, named("title"), false, colour("blue")));
        assert_eq!(mark("highlight all the prices"), (Mark::Highlight, named("prices"), true, None));
        assert_eq!(mark("where is the settings icon?"), (Mark::Arrow, named("settings icon"), false, None));
        let Some(Ask::Mark { from, on, .. }) = parse("draw an arrow from the search box to the cart") else { panic!() };
        assert_eq!((from, on), (Some(named("search box")), named("cart")));
    }

    #[test]
    fn typing_a_request_that_needs_no_model_never_wakes_it() {
        let mut woke = Vec::new();
        for whole in [
            "draw a cat next to a red house", "draw 3 stars and a moon", "draw an elephant with a hat", "draw me a birthday cake",
            "circle the save button", "draw an arrow to the start button", "underline the total", "highlight every price", "clear the drawings",
            "open notepad", "open the calculator", "close this window", "scroll down", "type hello there", "search for pizza near me",
        ] {
            let chars: Vec<char> = whole.chars().collect();
            for n in 1..=chars.len() {
                let part: String = chars[..n].iter().collect();
                if crate::engine::needs_model(&part) {
                    woke.push(part);
                }
            }
        }
        assert!(woke.is_empty(), "{woke:#?}");
        for asks in ["draw a zorblax", "what is on my screen", "summarize this page"] {
            assert!(crate::engine::needs_model(asks), "{asks}");
        }
        for (s, said) in [("cat", "a cat"), ("owl", "an owl"), ("3 stars", "3 stars"), ("cats", "cats"), ("red house", "a red house"), ("a cat and a dog", "a cat and a dog")] {
            assert_eq!(with_article(s), said);
        }
    }

    #[test]
    fn drawings_and_what_is_no_drawing() {
        let d = |s: &str, paint| Some(Ask::Draw { subject: s.into(), paint });
        assert_eq!(parse("draw a cat"), d("cat", false));
        assert_eq!(parse("Draw me a picture of a dog on my screen"), d("dog", false));
        assert_eq!(parse("draw a house in paint"), d("house", true));
        assert_eq!(parse("draw a red circle"), d("red circle", false));
        assert_eq!(parse("draw a red circle on the screen"), d("red circle", false));
        assert_eq!(parse("clear the drawing"), Some(Ask::Clear));
        assert_eq!(parse("erase the circles"), Some(Ask::Clear));
        for other in [
            "open notepad", "where is alaska", "clear the search box", "delete the file", "put it on the left",
            "find the doc that has invoice in it", "show me where i can change my name", "remove the background", "what is a circle",
        ] {
            assert_eq!(parse(other), None, "{other}");
        }
    }

    #[test]
    fn everyday_words_find_their_picture() {
        for (_, c) in ALSO {
            let c = c.chars().next().unwrap();
            assert!(pictures().iter().any(|(p, _)| *p == c), "{c} ({:x}) is in the font", c as u32);
        }
        for w in ["cat", "cats", "a hot dog", "palm tree", "octopus", "slice of pizza", "violin", "glasses", "foxes", "cherries", "unicorn", "penguin"] {
            assert!(glyph_for(no_article(w)).is_some() || w == "cherries", "{w}");
        }
        assert_eq!(glyph_for("cats"), glyph_for("cat"));
        assert_eq!(glyph_for("stars"), Some('\u{2B50}'));
        assert_eq!(glyph_for("flux capacitor"), None);
    }

    /// `CLAPPY_SHEET=<out.png> cargo test --lib sheet -- --ignored`: many drawings on one page,
    /// and one of them as it is drawn, to be looked at.
    #[test]
    #[ignore = "writes a picture to look at"]
    fn sheet() {
        let Some(out) = std::env::var_os("CLAPPY_SHEET") else { return };
        let _com = crate::capture::ComMtaGuard::enter();
        let subjects = [
            "a cat", "dog", "a house with a tree and a sun", "a blue cat", "three stars", "a cat riding a horse", "smiley face", "a red circle",
            "a dragon and a castle", "a rocket next to the moon", "a black horse", "the word hello", "a small dog and a big elephant", "a green arrow",
            "two pizzas", "a purple heart", "a spiral", "a wizard on a skateboard",
        ];
        let (cell, cols) = (300i32, 6i32);
        let rows = (subjects.len() as i32 + 5) / cols + 1;
        let (w, h) = (cell * cols, cell * rows);
        let mut img = Image::new(w as u32, h as u32);
        for (i, p) in img.px.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let dark = (i as i32 % w) / cell % 2 == 1;
            *p = if dark { [46, 30, 30, 255] } else { [244, 240, 236, 255] };
        }
        let mut pm = tiny_skia::PixmapMut::from_bytes(&mut img.px, w as u32, h as u32).unwrap();
        let at = |i: i32| Rect::new(i % cols * cell, i / cols * cell, (i % cols + 1) * cell, (i / cols + 1) * cell);
        for (i, s) in subjects.iter().enumerate() {
            match scene(s) {
                Ok(sc) => {
                    let (k, at) = sc.fit(at(i as i32), 0.8);
                    sc.draw(&mut pm, ink::Look { k, at, ms: f32::MAX, alpha: 1.0, bgra: true });
                }
                Err(m) => println!("{s}: no picture for {m:?}"),
            }
        }
        for (n, ms) in [90.0, 200.0, 300.0, 380.0, 460.0, 600.0].into_iter().enumerate() {
            let sc = scene("a cat").unwrap();
            let (k, at) = sc.fit(at((rows - 1) * cols + n as i32), 0.8);
            sc.draw(&mut pm, ink::Look { k, at, ms, alpha: 1.0, bgra: true });
        }
        std::fs::write(out, WicEncoder::new().unwrap().encode_png(&img).unwrap()).unwrap();
    }

    #[test]
    fn a_sentence_becomes_its_things() {
        let t = things("two small red apples and a house with a tree");
        let names: Vec<_> = t.iter().map(|t| (t.name.as_str(), t.count, t.rgb.is_some())).collect();
        assert_eq!(names, [("apples", 2, true), ("house", 1, false), ("tree", 1, false)]);
        assert!(things("a cat riding a horse")[0].rides);
    }

    #[test]
    fn a_scene_puts_the_sun_over_the_house_and_the_cat_on_the_horse() {
        let s = scene("a house with a sun").unwrap();
        let mid = |i: usize| {
            let ys: Vec<f32> = s.items[i].parts.iter().flat_map(|p| p.lines.iter().flatten().map(|p| p.1)).collect();
            ys.iter().sum::<f32>() / ys.len() as f32
        };
        assert!(mid(1) < mid(0), "the sun is above");
        assert_eq!(scene("a cat riding a horse").unwrap().items.len(), 2);
        assert_eq!(scene("three stars").unwrap().items.len(), 3);
        assert!(scene("a flux capacitor").is_err());
        assert!(scene_of("\u{1F9D9}\u{1F409}").is_some_and(|s| s.items.len() == 2));
        assert!(scene_of("wizard").is_none());
    }

    #[test]
    fn skydive_stick_figures_text_callouts_workflows_and_custom_vectors() {
        // 1. Instant vector stick figures with expressive poses (0 ms, no model!)
        for pose in [
            "draw a stick figure",
            "draw a waving stick figure",
            "draw a running stick figure on screen",
            "draw a celebrating stick figure",
            "draw two stick figures",
            "draw a wireframe",
            "draw a bar chart",
        ] {
            let Some(Ask::Draw { subject, paint: false }) = parse(pose) else {
                panic!("expected Draw for {pose:?}");
            };
            assert!(scene(&subject).is_ok(), "scene failed for {subject:?}");
            assert!(!crate::engine::needs_model(pose), "should not wake model: {pose:?}");
        }

        // 2. Instant on-screen text (preserves casing, position, color, size; never steals form typing!)
        assert_eq!(
            parse(r#"put "Hello Skydive" on the top right of the screen in cyan"#),
            Some(Ask::Text {
                text: "Hello Skydive".into(),
                at: ScreenSpot::TopRight,
                rgb: colour("cyan"),
                size: TextSize::Medium,
            })
        );
        assert_eq!(
            parse("write huge Focus Mode on screen in red"),
            Some(Ask::Text {
                text: "Focus Mode".into(),
                at: ScreenSpot::Center,
                rgb: colour("red"),
                size: TextSize::Huge,
            })
        );
        assert!(!crate::engine::needs_model("write Hello World on screen"));
        assert_eq!(parse("write meet at noon in the notes"), None);

        // 3. Instant UI callout
        assert_eq!(
            parse("label the Save button as Click here"),
            Some(Ask::Callout {
                target: named("save button"),
                text: "Click here".into(),
                number: None,
                rgb: None,
            })
        );

        // 4. Instant explicit workflow (0 ms) vs page-aware workflow
        let Some(Ask::Workflow { steps, target_page: None, .. }) =
            parse("sketch out the workflow: Login -> Dashboard -> Export PDF")
        else {
            panic!("expected explicit workflow");
        };
        assert_eq!(steps, vec!["Login", "Dashboard", "Export PDF"]);
        assert!(!crate::engine::needs_model("sketch out the workflow: Login -> Dashboard -> Export PDF"));

        let Some(Ask::Workflow { steps, target_page: Some(goal), .. }) =
            parse("sketch out the workflow to the billing page")
        else {
            panic!("expected page workflow");
        };
        assert!(steps.is_empty());
        assert_eq!(goal, "the billing page");

        // 5. Arbitrary custom vector JSON parsing
        let vec_json = r#"```json
{"strokes":[{"color":"cyan","lines":[[[10,80],[50,10],[90,80],[10,80]]]}]}
```"#;
        let sc = scene_from_vector_json(vec_json).expect("valid custom vector scene");
        assert_eq!(sc.items.len(), 1);
        assert!(sc.size.0 > 0.5 && (sc.size.1 - 1.0).abs() < 1e-3);
    }
}

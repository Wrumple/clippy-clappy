//! Finding what a mark goes round: "circle the save button", "highlight all the links". The
//! window's own controls answer first, then the words Windows reads off it (OCR); only what
//! neither names is left to the model.

use crate::capture::{Image, Rect, grab_screen_gdi, grab_window_print};
use crate::controls::{self, Kind, name_score};
use crate::ground;
use crate::privacy::PrivacyGuard;

#[derive(Clone, Debug)]
pub struct Found {
    pub rect: Rect,
    pub name: String,
}

/// At most this many marks for "all the ...".
const MOST: usize = 12;

/// The kind of control a name ends in ("save button"), and the name without it.
fn kind_named(name: &str) -> (&str, Option<&'static [Kind]>) {
    let (head, last) = name.rsplit_once(' ').unwrap_or(("", name));
    let kinds: &'static [Kind] = match last.strip_suffix('s').unwrap_or(last) {
        "button" | "icon" => &[Kind::Button],
        "link" => &[Kind::Link],
        "tab" => &[Kind::Tab],
        "menu" => &[Kind::MenuItem, Kind::Button],
        "checkbox" | "switch" | "toggle" => &[Kind::Check, Kind::Button],
        "field" | "box" | "input" | "bar" => &[Kind::Text, Kind::Combo],
        "option" | "item" => &[Kind::ListItem, Kind::Radio, Kind::MenuItem],
        _ => return (name, None),
    };
    (head, Some(kinds))
}

/// How well a control called `name` of `kind` answers to `query`, 0 when it does not.
fn fit(query: &str, name: &str, kind: Kind) -> u32 {
    let (head, kinds) = kind_named(query);
    let whole = name_score(query, name);
    let bare = if head.is_empty() { 0 } else { name_score(head, name) };
    let of_kind = kinds.is_some_and(|k| k.contains(&kind));
    let score = whole.max(bare);
    if score < 70 {
        return 0;
    }
    score * 2 + u32::from(of_kind) * 5 + u32::from(kind == Kind::Button || kind == Kind::Link)
}

/// One word read off the screen.
#[derive(Clone, Debug)]
pub struct Word {
    pub text: String,
    pub rect: Rect,
    pub line: usize,
}

fn bare(s: &str) -> String {
    s.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase()
}

fn join(a: Rect, b: Rect) -> Rect {
    Rect::new(a.l.min(b.l), a.t.min(b.t), a.r.max(b.r), a.b.max(b.b))
}

fn is_price(w: &str) -> bool {
    let t = w.trim_start_matches(['(', '~']);
    t.starts_with(['$', '\u{20AC}', '\u{A3}']) && t.chars().nth(1).is_some_and(|c| c.is_ascii_digit())
}

/// The runs of words that say `name`, each with the box round it.
pub fn in_words(words: &[Word], name: &str) -> Vec<Found> {
    if matches!(name, "price" | "prices" | "amounts" | "cost" | "costs") {
        return words
            .iter()
            .filter(|w| is_price(&w.text))
            .map(|w| Found { rect: w.rect, name: w.text.clone() })
            .collect();
    }
    let look = |want: &[String]| -> Vec<Found> {
        if want.is_empty() {
            return Vec::new();
        }
        words
            .windows(want.len())
            .filter(|run| run.iter().all(|w| w.line == run[0].line) && run.iter().zip(want).all(|(w, n)| bare(&w.text) == *n))
            .map(|run| Found {
                rect: run.iter().skip(1).fold(run[0].rect, |r, w| join(r, w.rect)),
                name: run.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" "),
            })
            .collect()
    };
    let split = |s: &str| s.split_whitespace().map(bare).filter(|w| !w.is_empty()).collect::<Vec<_>>();
    let whole = look(&split(name));
    if !whole.is_empty() {
        return whole;
    }
    let (head, kinds) = kind_named(name);
    if kinds.is_some() { look(&split(head)) } else { Vec::new() }
}

/// The front window's words in reading order, private windows painted black first.
fn read_words(monitor: Rect, extra_private: &[String]) -> Vec<Word> {
    let window = ground::resolve_window("foreground", extra_private);
    let shot = window
        .as_ref()
        .and_then(|w| grab_window_print(w.h()).ok())
        .or_else(|| grab_screen_gdi(monitor).ok().map(|i| (i, monitor)));
    let Some((mut img, at)): Option<(Image, Rect)> = shot else { return Vec::new() };
    PrivacyGuard::new(extra_private.to_vec()).mask_image(&mut img, at);
    ground::read_ocr_words(&img)
        .into_iter()
        .map(|(text, r, line)| Word { text, rect: Rect::new(r.l + at.l, r.t + at.t, r.r + at.l, r.b + at.t), line })
        .collect()
}

/// What on the screen answers to `name`. Empty: nothing by that name (a look: "the red car").
pub fn find(name: &str, every: bool, monitor: Rect, extra_private: &[String]) -> Vec<Found> {
    let t0 = std::time::Instant::now();
    if let Some(snap) = controls::snapshot(extra_private) {
        eprintln!("[marks] {} controls in {:?} ({} ms)", snap.controls.len(), snap.title, t0.elapsed().as_millis());
        let shown = |c: &&controls::Control| c.visible && monitor.contains(c.center().0, c.center().1);
        // "all the buttons": the kind alone
        if every && let ("", Some(kinds)) = kind_named(name) {
            let all: Vec<Found> = snap
                .controls
                .iter()
                .filter(shown)
                .filter(|c| kinds.first() == Some(&c.kind))
                .take(MOST)
                .map(|c| Found { rect: c.rect, name: c.name.clone() })
                .collect();
            if !all.is_empty() {
                return all;
            }
        }
        let mut hits: Vec<(u32, Found)> = snap
            .controls
            .iter()
            .filter(shown)
            .filter_map(|c| {
                let s = fit(name, &c.name, c.kind);
                (s > 0).then(|| (s, Found { rect: c.rect, name: c.name.clone() }))
            })
            .collect();
        // best name first; of two alike the smaller (the button, not the row it sits in)
        hits.sort_by_key(|(s, f)| (std::cmp::Reverse(*s), i64::from(f.rect.w()) * i64::from(f.rect.h())));
        if !hits.is_empty() {
            let top = hits[0].0;
            let keep = if every { MOST } else { 1 };
            return hits.into_iter().filter(|(s, _)| !every || *s + 30 >= top).take(keep).map(|(_, f)| f).collect();
        }
    }
    let words = read_words(monitor, extra_private);
    eprintln!("[marks] {} words read ({} ms)", words.len(), t0.elapsed().as_millis());
    let mut seen = in_words(&words, name);
    seen.retain(|f| monitor.contains(f.rect.l, f.rect.t));
    seen.truncate(if every { MOST } else { 1 });
    seen
}

/// Where an arrow to `r` starts: off the side with the most room.
pub fn arrow_start(r: Rect, screen: Rect, scale: f32) -> (i32, i32) {
    let (cx, cy) = ((r.l + r.r) / 2, (r.t + r.b) / 2);
    let far = (90.0 * scale) as i32;
    let x = if cx - screen.l > screen.r - cx { r.l - far } else { r.r + far };
    let y = if cy - screen.t > screen.b - cy { r.t - far } else { r.b + far };
    (x.clamp(screen.l + 8, screen.r - 8), y.clamp(screen.t + 8, screen.b - 8))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(text: &str, l: i32, line: usize) -> Word {
        Word { text: text.into(), rect: Rect::new(l, line as i32 * 20, l + 40, line as i32 * 20 + 14), line }
    }

    #[test]
    fn a_control_is_known_by_its_name_with_or_without_its_kind() {
        assert!(fit("save button", "Save", Kind::Button) > fit("save button", "Save", Kind::ListItem));
        assert!(fit("save button", "Save", Kind::Button) > 0);
        assert!(fit("search box", "Search", Kind::Text) > 0);
        assert_eq!(fit("save button", "Open", Kind::Button), 0);
        assert!(fit("sign in", "Sign in", Kind::Link) > fit("sign in", "Sign in to sync your data", Kind::Button));
    }

    #[test]
    fn words_on_the_screen_are_found_as_a_run_on_one_line() {
        let page = [w("Order", 0, 0), w("total:", 50, 0), w("$19.99", 100, 0), w("Order", 0, 1), w("now", 0, 2), w("$5", 60, 2)];
        let hit = in_words(&page, "order total");
        assert_eq!(hit.len(), 1);
        assert_eq!((hit[0].rect.l, hit[0].rect.r), (0, 90));
        assert!(in_words(&page, "order now").is_empty(), "not across two lines");
        assert_eq!(in_words(&page, "prices").len(), 2);
    }

    #[test]
    fn an_arrow_starts_where_there_is_room() {
        let screen = Rect::new(0, 0, 1000, 800);
        assert_eq!(arrow_start(Rect::new(10, 10, 60, 30), screen, 1.0), (150, 120));
        assert_eq!(arrow_start(Rect::new(900, 700, 960, 720), screen, 1.0), (810, 610));
    }
}

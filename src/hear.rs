//! What was meant by a name that is nearly one: "open egde", "open hedge" for Edge. Typing slips
//! and speech slips both leave a word one or two letters, or one sound, from the real one.

/// Names people open that need no Start menu to be known (each resolves in `reflex`).
pub const NAMES: &[&str] = &[
    "edge", "microsoft edge", "chrome", "google chrome", "firefox", "brave", "opera", "browser", "notepad", "calculator",
    "settings", "file explorer", "explorer", "terminal", "task manager", "paint", "snipping tool", "microsoft store", "clock",
    "photos", "downloads", "documents", "pictures", "videos", "desktop", "recycle bin", "vs code", "visual studio code",
    "visual studio", "powershell", "command prompt", "cursor", "word", "excel", "powerpoint", "onenote", "teams",
    "microsoft teams", "steam", "obsidian", "vlc", "obs studio", "photoshop", "blender", "gimp", "audacity", "itunes", "signal",
    "zoom", "minecraft", "youtube", "google", "gmail", "github", "reddit", "twitch", "netflix", "amazon", "twitter", "chatgpt",
    "claude", "perplexity", "wikipedia", "google maps", "google drive", "google docs", "google sheets", "google calendar",
    "outlook", "stack overflow", "linkedin", "instagram", "tiktok", "facebook", "whatsapp", "discord", "spotify", "telegram",
    "slack", "notion", "figma", "bluetooth settings", "display settings", "wifi settings", "sound settings",
    "network settings", "windows update settings",
];

fn squash(s: &str) -> Vec<char> {
    s.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect()
}

/// Letters to change, add, drop or swap to get from `a` to `b`; more than `most` is `None`.
pub fn slips(a: &[char], b: &[char], most: usize) -> Option<usize> {
    if a.len().abs_diff(b.len()) > most {
        return None;
    }
    let mut two: Vec<usize> = Vec::new();
    let mut one: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut row = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            let same = a[i - 1] == b[j - 1];
            row[j] = (one[j] + 1).min(row[j - 1] + 1).min(one[j - 1] + usize::from(!same));
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                row[j] = row[j].min(two[j - 2] + 1);
            }
        }
        two = std::mem::replace(&mut one, row);
    }
    let d = one[b.len()];
    (d <= most).then_some(d)
}

/// How a word sounds, roughly: vowels only where it starts, letters that sound alike as one.
/// "edge", "age" and "etch" are one sound; "chrome" and "crome" are one.
pub fn sound(s: &str) -> String {
    let w = squash(s);
    let mut out = String::new();
    let mut i = 0;
    while i < w.len() {
        let (c, next, after) = (w[i], w.get(i + 1).copied(), w.get(i + 2).copied());
        let (code, step) = match (c, next) {
            ('d', Some('g')) if matches!(after, Some('e' | 'i' | 'y')) => ('J', 2),
            ('t', Some('c')) if after == Some('h') => ('J', 3),
            ('c', Some('h')) if matches!(after, Some('r' | 'l')) => ('K', 2),
            ('c', Some('h')) => ('J', 2),
            ('s', Some('h')) => ('X', 2),
            ('p', Some('h')) => ('F', 2),
            ('t', Some('h')) => ('T', 2),
            ('g', Some('e' | 'i' | 'y')) => ('J', 1),
            ('c', Some('e' | 'i' | 'y')) => ('S', 1),
            ('c' | 'k' | 'q' | 'g', _) => ('K', 1),
            ('b' | 'p', _) => ('P', 1),
            ('d' | 't', _) => ('T', 1),
            ('f' | 'v', _) => ('F', 1),
            ('s' | 'z', _) => ('S', 1),
            ('m' | 'n', _) => ('N', 1),
            ('x', _) => ('S', 1),
            ('a' | 'e' | 'i' | 'o' | 'u', _) if out.is_empty() => ('A', 1),
            ('a' | 'e' | 'i' | 'o' | 'u' | 'y' | 'h' | 'w', _) => ('-', 1),
            _ => (c, 1),
        };
        if code != '-' && !out.ends_with(code) {
            out.push(code);
        }
        i += step;
    }
    out
}

/// The one name `said` is nearly, or `None`: nothing near, or two equally near.
/// A short word gets one slip, a long one two; a word that only sounds like a name counts when
/// it is about as long and starts alike.
pub fn closest<'a>(said: &str, names: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let q = squash(said);
    if q.len() < 3 {
        return None;
    }
    let (heard, most) = (sound(said), if q.len() <= 6 { 1 } else { 2 });
    let mut best: Option<(usize, &str)> = None;
    let mut tie = false;
    for name in names {
        let n = squash(name);
        if n.len() < 3 {
            continue;
        }
        // a name of three letters is one slip from half the dictionary
        let near = if n.len() >= 4 { slips(&q, &n, most).filter(|d| *d < n.len() / 2 || *d == 1) } else { None };
        let alike = n.len() >= 4 && q.len().abs_diff(n.len()) <= 2 && sound(name) == heard && (heard.len() >= 3 || heard == "AJ");
        let Some(cost) = near.map(|d| d * 2).or_else(|| alike.then_some(3)) else { continue };
        match best {
            Some((c, was)) if cost == c && squash(was) != n => tie = true,
            Some((c, _)) if cost >= c => {}
            _ => (best, tie) = (Some((cost, name)), false),
        }
    }
    best.filter(|_| !tie).map(|(_, n)| n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_misses_find_their_name_and_other_words_do_not() {
        for (said, meant) in [
            ("egde", "edge"), ("hedge", "edge"), ("edg", "edge"), ("age", "edge"), ("ledge", "edge"), ("crome", "chrome"), ("chrom", "chrome"),
            ("google crome", "google chrome"), ("note pad", "notepad"), ("notpad", "notepad"), ("calculater", "calculator"),
            ("spotifi", "spotify"), ("spot a fly", "spotify"), ("discorde", "discord"), ("this cord", "discord"), ("you tube", "youtube"), ("utube", "youtube"),
            ("file explore", "file explorer"), ("steem", "steam"), ("fire fox", "firefox"), ("power shell", "powershell"),
            ("task manger", "task manager"), ("git hub", "github"), ("chat gpt", "chatgpt"), ("blendr", "blender"), ("setting", "settings"),
        ] {
            assert_eq!(closest(said, NAMES.iter().copied()), Some(meant), "{said} sounds {:?}", sound(said));
        }
        for other in ["penguin", "the door", "menu", "bank account", "my email", "garage", "sidebar", "pizza", "a", "link", "report", "bed", "house", "dana", "file", "save"] {
            assert_eq!(closest(other, NAMES.iter().copied()), None, "{other}");
        }
    }
}

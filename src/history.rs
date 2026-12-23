//! What was asked and what came of it, one JSON line each, in
//! `%LOCALAPPDATA%\ClippyClappy\history.jsonl` on this PC only: a command that went wrong can be
//! looked up and made a test (`tests/e2e/e2e_everyday.py`). Sentences not said to Clippy are
//! never written.

use serde_json::json;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Past this size the older half goes.
const MOST: u64 = 1 << 20;

fn file() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA").map(|p| PathBuf::from(p).join("ClippyClappy").join("history.jsonl"))
}

/// What was typed for the user may be a password: only that something was typed is kept.
fn without_typed(asked: &str, came: &str) -> (String, String) {
    let low = asked.to_lowercase();
    if low.contains("password") || low.split(|c: char| !c.is_alphanumeric()).any(|w| ["type", "enter", "write", "fill", "put"].contains(&w)) {
        return ("(typing)".into(), String::new());
    }
    (asked.to_string(), came.to_string())
}

/// `how`: the tier that settled it ("reflex", "plan", ...), "blocked" or "error".
pub fn note(asked: &str, how: &str, came: &str) {
    let (asked, came) = without_typed(asked, came);
    if let Some(p) = file() {
        let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        append(&p, &json!({"at": at, "asked": asked, "how": how, "came": came}).to_string(), MOST);
    }
}

fn append(path: &Path, line: &str, most: u64) {
    if std::fs::metadata(path).is_ok_and(|m| m.len() > most)
        && let Ok(all) = std::fs::read_to_string(path)
    {
        let lines: Vec<&str> = all.lines().collect();
        let _ = std::fs::write(path, lines[lines.len() / 2..].join("\n") + "\n");
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(f, "{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_words_are_not_kept() {
        assert_eq!(without_typed("type hunter2", "Typed \"hunter2\""), ("(typing)".into(), String::new()));
        assert_eq!(without_typed("open edge", "Opened Edge").0, "open edge");
    }

    #[test]
    fn a_full_history_keeps_its_newer_half() {
        let p = std::env::temp_dir().join(format!("clappy-history-{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&p);
        for i in 0..5 {
            append(&p, &format!("line {i}"), 20);
        }
        let all = std::fs::read_to_string(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        assert!(!all.contains("line 0") && all.ends_with("line 4\n"), "{all}");
    }
}

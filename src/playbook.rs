//! Local Playbook Memory (100% on-device under `%LOCALAPPDATA%\ClippyClappy\`):
//! - `playbooks.json`: concise vision step hints for similar past tasks
//! - `uia_playbooks.json`: compiled, non-destructive UIA step programs that replay repeated
//!   workflows in ~50 ms with zero model calls (every control is re-verified live before acting).
//!
//! Never stores private-window or destructive/spend tasks.

use serde_json::{Value, json};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct PlaybookEntry {
    pub prompt: String,
    pub steps: Vec<String>,
}

/// One compiled, deterministic UIA step stored for 0-model replay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledStep {
    pub op: String,
    pub name: String,
    pub value: String,
}

/// One compiled UIA workflow bound to a specific window title and normalized task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UiaPlaybook {
    pub window: String,
    pub task: String,
    pub steps: Vec<CompiledStep>,
}

fn playbook_path() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA")
        .map(|p| PathBuf::from(p).join("ClippyClappy").join("playbooks.json"))
}

fn uia_playbook_path() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA")
        .map(|p| PathBuf::from(p).join("ClippyClappy").join("uia_playbooks.json"))
}

fn norm_key(s: &str) -> String {
    s.to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// The task as said, but for case, spacing and how the sentence ends. Signs stay: "C#" is not
/// "C++", and -5 is not 5.
fn task_key(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase().trim_end_matches(['.', '!', '?', ' ']).to_string()
}

/// What was typed is in the task as it is now, capitals and all, where it was in it then.
fn types_the_same(e: &UiaPlaybook, task: &str) -> bool {
    e.steps.iter().all(|s| s.value.is_empty() || !e.task.contains(&s.value) || task.contains(&s.value))
}

/// True when a compiled step touches a high-stakes/irreversible action (send, buy, pay, delete,
/// cancel order, reset, sign out) and must NOT be auto-replayed without the model + gates.
pub fn is_risky_step(step: &CompiledStep) -> bool {
    if !matches!(step.op.as_str(), "press" | "open") {
        return false;
    }
    let low = norm_key(&step.name);
    const RISKY: &[&str] = &[
        "send", "post", "publish", "submit", "buy", "pay", "purchase", "donate", "place order", "place your order", "confirm order",
        "order now", "checkout", "check out", "delete", "remove", "erase", "wipe", "empty", "clear", "uninstall",
        "discard", "format", "cancel order", "cancel booking", "withdraw", "transfer", "unsubscribe",
        "reset", "sign out", "log out", "shut down", "restart",
    ];
    // Wherever it stands: "Yes, delete it", "Add and send".
    let low = format!(" {low} ");
    crate::gate::requires_confirmation(&step.name) || RISKY.iter().any(|r| low.contains(&format!(" {r} ")))
}

/// Words of a secret in a task, or a number as long as a card's: such a task is never written down.
pub fn is_secret(text: &str) -> bool {
    const SECRET: &[&str] = &[
        "password", "passwords", "passcode", "passphrase", "pin", "secret", "token", "api key", "cvv", "cvc", "card number", "credit card", "social security", "ssn", "seed phrase",
        "recovery code", "2fa",
    ];
    let low = format!(" {} ", norm_key(text));
    let long_number = text
        .split(|c: char| !(c.is_ascii_digit() || c == ' ' || c == '-'))
        .any(|run| (12..=19).contains(&run.chars().filter(char::is_ascii_digit).count()));
    long_number || SECRET.iter().any(|w| low.contains(&format!(" {w} ")))
}

fn load_uia_from(path: &Path) -> Vec<UiaPlaybook> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(&raw) else {
        return Vec::new();
    };
    arr.into_iter()
        .filter_map(|v| {
            let window = v["window"].as_str()?.to_string();
            let task = v["task"].as_str()?.to_string();
            let steps: Vec<CompiledStep> = v["steps"]
                .as_array()?
                .iter()
                .filter_map(|s| {
                    Some(CompiledStep {
                        op: s["op"].as_str()?.to_string(),
                        name: s["name"].as_str()?.to_string(),
                        value: s["value"].as_str().unwrap_or("").to_string(),
                    })
                })
                .collect();
            (!window.is_empty() && !task.is_empty() && !steps.is_empty()).then_some(UiaPlaybook {
                window,
                task,
                steps,
            })
        })
        .collect()
}

fn save_uia_to(path: &Path, entries: &[UiaPlaybook]) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return;
    }
    let payload: Vec<Value> = entries
        .iter()
        .map(|e| {
            json!({
                "window": e.window,
                "task": e.task,
                "steps": e.steps.iter().map(|s| json!({
                    "op": s.op,
                    "name": s.name,
                    "value": s.value,
                })).collect::<Vec<_>>(),
            })
        })
        .collect();
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    if std::fs::write(&tmp, Value::Array(payload).to_string()).is_ok()
        && std::fs::rename(&tmp, path).is_err()
    {
        let _ = std::fs::remove_file(path);
        if std::fs::rename(&tmp, path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

/// Find an exact compiled UIA playbook for `(window_title, task)`.
pub fn find_uia(window_title: &str, task: &str) -> Option<Vec<CompiledStep>> {
    let path = uia_playbook_path()?;
    find_uia_in(&path, window_title, task)
}

fn find_uia_in(path: &Path, window_title: &str, task: &str) -> Option<Vec<CompiledStep>> {
    let (wk, tk) = (norm_key(window_title), task_key(task));
    if wk.is_empty() || tk.is_empty() {
        return None;
    }
    load_uia_from(path)
        .into_iter()
        .find(|e| norm_key(&e.window) == wk && task_key(&e.task) == tk && types_the_same(e, task))
        .filter(|e| !e.steps.iter().any(is_risky_step))
        .map(|e| e.steps)
}

/// Record a succeeded, non-private, non-destructive UIA workflow for instant future replay.
pub fn record_uia(window_title: &str, task: &str, steps: &[CompiledStep]) {
    let Some(path) = uia_playbook_path() else { return };
    record_uia_in(&path, window_title, task, steps);
}

fn record_uia_in(path: &Path, window_title: &str, task: &str, steps: &[CompiledStep]) {
    let (wk, tk) = (norm_key(window_title), task_key(task));
    if wk.is_empty() || tk.is_empty() || steps.is_empty() || steps.len() > 16 {
        return;
    }
    if steps.iter().any(is_risky_step) || is_secret(task) || steps.iter().any(|s| is_secret(&s.name) || is_secret(&s.value)) {
        return;
    }
    let mut all = load_uia_from(path);
    all.retain(|e| !(norm_key(&e.window) == wk && task_key(&e.task) == tk));
    all.push(UiaPlaybook {
        window: window_title.trim().to_string(),
        task: task.trim().to_string(),
        steps: steps.to_vec(),
    });
    if all.len() > 128 {
        let drop_n = all.len() - 128;
        all.drain(..drop_n);
    }
    save_uia_to(path, &all);
}

/// Drop a workflow that no longer fits its window.
pub fn forget_uia(window_title: &str, task: &str) {
    if let Some(path) = uia_playbook_path() {
        forget_uia_in(&path, window_title, task);
    }
}

fn forget_uia_in(path: &Path, window_title: &str, task: &str) {
    let (wk, tk) = (norm_key(window_title), task_key(task));
    let mut all = load_uia_from(path);
    let had = all.len();
    all.retain(|e| !(norm_key(&e.window) == wk && task_key(&e.task) == tk));
    if all.len() != had {
        save_uia_to(path, &all);
    }
}

fn tokenize(s: &str) -> HashSet<String> {
    s.to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 2)
        .map(str::to_string)
        .collect()
}

fn jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f32;
    let union = a.union(b).count() as f32;
    inter / union.max(1.0)
}

pub fn load_all() -> Vec<PlaybookEntry> {
    let Some(path) = playbook_path() else {
        return Vec::new();
    };
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(&raw) else {
        return Vec::new();
    };
    arr.into_iter()
        .filter_map(|v| {
            let prompt = v["prompt"].as_str()?.to_string();
            let steps: Vec<String> = v["steps"]
                .as_array()?
                .iter()
                .filter_map(|s| s.as_str().map(str::to_string))
                .collect();
            (!prompt.is_empty() && !steps.is_empty()).then_some(PlaybookEntry { prompt, steps })
        })
        .collect()
}

/// Find the closest previously succeeded playbook if token overlap >= 0.45.
pub fn find_hint(prompt: &str) -> Option<String> {
    find_hint_in(prompt, &load_all())
}

pub fn find_hint_in(prompt: &str, entries: &[PlaybookEntry]) -> Option<String> {
    let q = tokenize(prompt);
    let mut best: Option<(f32, &PlaybookEntry)> = None;
    for e in entries {
        let score = jaccard(&q, &tokenize(&e.prompt));
        if score >= 0.45 && best.is_none_or(|(bs, _)| score > bs) {
            best = Some((score, e));
        }
    }
    let (_, hit) = best?;
    let steps = hit
        .steps
        .iter()
        .take(8)
        .enumerate()
        .map(|(i, s)| format!("{}. {s}", i + 1))
        .collect::<Vec<_>>()
        .join(" -> ");
    Some(format!(
        "Local memory (similar past task {:?} succeeded via): {steps}",
        hit.prompt
    ))
}

/// Record a succeeded non-private task (at most 64 recent playbooks retained locally).
pub fn record_success(prompt: &str, steps: &[String]) {
    let clean_prompt = prompt.trim();
    if clean_prompt.is_empty() || steps.is_empty() || is_secret(clean_prompt) || steps.iter().any(|s| is_secret(s)) {
        return;
    }
    let Some(path) = playbook_path() else {
        return;
    };
    let mut all = load_all();
    all.retain(|e| !e.prompt.eq_ignore_ascii_case(clean_prompt));
    all.push(PlaybookEntry {
        prompt: clean_prompt.to_string(),
        steps: steps.iter().take(12).cloned().collect(),
    });
    if all.len() > 64 {
        let drop_n = all.len() - 64;
        all.drain(..drop_n);
    }
    let payload: Vec<Value> = all
        .into_iter()
        .map(|e| json!({"prompt": e.prompt, "steps": e.steps}))
        .collect();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    // Reject symlink/reparse point at target path and write atomically via sibling temp file.
    if let Ok(meta) = std::fs::symlink_metadata(&path)
        && meta.file_type().is_symlink()
    {
        return;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    let json_bytes = Value::Array(payload).to_string();
    if std::fs::write(&tmp, json_bytes).is_ok()
        && std::fs::rename(&tmp, &path).is_err()
    {
        // Windows rename fails if destination already exists: fall back cleanly to remove+rename.
        let _ = std::fs::remove_file(&path);
        if std::fs::rename(&tmp, &path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_similar_playbook_and_ignores_unrelated() {
        let entries = vec![PlaybookEntry {
            prompt: "Open Windows Settings and toggle dark mode".into(),
            steps: vec![
                "Open Settings".into(),
                "Click Personalization".into(),
                "Click Colors".into(),
            ],
        }];
        let hit = find_hint_in("Windows Settings toggle dark mode", &entries).unwrap();
        assert!(hit.contains("Personalization"));
        assert!(find_hint_in("Play music in Spotify", &entries).is_none());
    }

    #[test]
    fn what_cannot_be_undone_is_never_replayed_wherever_the_word_stands() {
        let press = |name: &str| CompiledStep { op: "press".into(), name: name.into(), value: String::new() };
        for name in ["Yes, delete it", "Add and send", "Place your order", "Permanently delete", "Check out", "Pay invoice"] {
            assert!(is_risky_step(&press(name)), "{name}");
        }
        for name in ["Settings", "Resend later", "Next", "Undo", "Formatting"] {
            assert!(!is_risky_step(&press(name)), "{name}");
        }
    }

    #[test]
    fn a_task_with_a_secret_in_it_is_not_written_down() {
        let path = std::env::temp_dir().join(format!("clappy-uia-secret-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let typed = |text: &str| vec![CompiledStep { op: "type".into(), name: "Name".into(), value: text.into() }];
        for (task, text) in [("fill in my password hunter2", "hunter2"), ("put the pin 4711 in", "4711"), ("fill the box", "4111 1111 1111 1111")] {
            record_uia_in(&path, "Shop", task, &typed(text));
        }
        assert!(!path.exists(), "{}", std::fs::read_to_string(&path).unwrap_or_default());
        record_uia_in(&path, "Shop", "put Ann in the name field", &typed("Ann"));
        assert!(find_uia_in(&path, "Shop", "put Ann in the name field").is_some());
        let _ = std::fs::remove_file(&path);
        assert!(!is_secret("open the spinning wheel") && !is_secret("call 907 555 0100"));
    }

    #[test]
    fn compiled_uia_playbook_roundtrips_safe_steps_and_blocks_risky_ones() {
        let path = std::env::temp_dir().join(format!("clappy-uia-pb-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let safe = vec![
            CompiledStep { op: "press".into(), name: "Account".into(), value: String::new() },
            CompiledStep { op: "turn_on".into(), name: "Dark theme".into(), value: String::new() },
        ];
        record_uia_in(&path, "Harbor Shop", "turn on dark theme", &safe);
        let got = find_uia_in(&path, "harbor shop", "Turn on dark theme!").unwrap();
        assert_eq!(got, safe);
        assert!(find_uia_in(&path, "Other App", "turn on dark theme").is_none());
        forget_uia_in(&path, "Harbor Shop", "turn on dark theme");
        assert!(find_uia_in(&path, "harbor shop", "turn on dark theme").is_none());

        let risky = vec![CompiledStep { op: "press".into(), name: "Place order".into(), value: String::new() }];
        record_uia_in(&path, "Harbor Shop", "buy it", &risky);
        assert!(find_uia_in(&path, "Harbor Shop", "buy it").is_none());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_task_that_differs_by_a_sign_or_a_capital_is_another_task() {
        let path = std::env::temp_dir().join(format!("clappy-signs-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let typed = |v: &str| vec![CompiledStep { op: "type".into(), name: "Language".into(), value: v.into() }];
        for (asked, value) in [("type C++ in the language field", "C++"), ("set the offset to -5", "-5"), ("type Hello in the title", "Hello")] {
            record_uia_in(&path, "Editor", asked, &typed(value));
        }
        let find = |task: &str| find_uia_in(&path, "Editor", task).map(|s| s[0].value.clone());
        assert_eq!(find("Type C++ in the  language field."), Some("C++".into()));
        assert_eq!(find("set the offset to -5"), Some("-5".into()));
        for other in ["type C# in the language field", "type C in the language field", "set the offset to 5", "type HELLO in the title"] {
            assert_eq!(find(other), None, "{other}");
        }
        let _ = std::fs::remove_file(&path);
    }
}

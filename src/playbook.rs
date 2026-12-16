//! Local Playbook Memory (100% on-device under `%LOCALAPPDATA%\ClippyClappy\playbooks.json`):
//! Records concise step summaries from successful non-private tasks so repeat or similar workflows
//! execute faster and more reliably with small 4B models. Never stores private-window tasks.

use serde_json::{Value, json};
use std::collections::HashSet;
use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct PlaybookEntry {
    pub prompt: String,
    pub steps: Vec<String>,
}

fn playbook_path() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA")
        .map(|p| PathBuf::from(p).join("ClippyClappy").join("playbooks.json"))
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
    if clean_prompt.is_empty() || steps.is_empty() {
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
}

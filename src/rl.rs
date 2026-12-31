//! Opt-in local RL trajectory logger (`%LOCALAPPDATA%\ClippyClappy\rl-trajectories`):
//! Captures verified non-private vision steps (`episodes.jsonl` + `frames/*.jpg`) AND complete
//! UIA planner episodes (`planner_episodes.jsonl`) ready for offline SFT / RFT / GRPO runs.
//! Never writes any turn where a private window was visible or blocked.

use serde_json::{Value, json};
use std::io::Write;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// One model turn recorded during a UIA planner run (`plan`, `split`, `escalate`, or `subsidy`).
#[derive(Clone, Debug)]
pub struct PlannerTurnRecord {
    pub kind: String,
    pub prompt: String,
    pub answer: String,
    pub local_attempt: Option<String>,
    pub latency_ms: u128,
}

fn rl_dir() -> Option<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA")?;
    Some(PathBuf::from(base).join("ClippyClappy").join("rl-trajectories"))
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

/// Append one clean, non-private planner episode (all turns + executed steps + outcome) for
/// SFT / RFT / GRPO training (`train/collect_data.py --from-rl-logs`).
#[allow(clippy::too_many_arguments)]
pub fn record_planner_episode(
    task: &str,
    model: &str,
    turns: &[PlannerTurnRecord],
    done: &[String],
    outcome: &str,
    ok: bool,
    total_ms: u128,
    saw_private: bool,
) {
    let Some(dir) = rl_dir() else { return };
    record_planner_episode_in(&dir, task, model, turns, done, outcome, ok, total_ms, saw_private);
}

#[allow(clippy::too_many_arguments)]
fn record_planner_episode_in(
    dir: &std::path::Path,
    task: &str,
    model: &str,
    turns: &[PlannerTurnRecord],
    done: &[String],
    outcome: &str,
    ok: bool,
    total_ms: u128,
    saw_private: bool,
) {
    if saw_private || turns.is_empty() {
        return;
    }
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let jsonl = dir.join("planner_episodes.jsonl");
    if let Ok(meta) = std::fs::symlink_metadata(&jsonl)
        && meta.file_type().is_symlink()
    {
        return;
    }
    let turn_vals: Vec<Value> = turns
        .iter()
        .map(|t| {
            json!({
                "kind": t.kind,
                "prompt": t.prompt,
                "answer": t.answer,
                "local_attempt": t.local_attempt,
                "latency_ms": t.latency_ms,
            })
        })
        .collect();
    let reward: f32 = if !ok {
        -1.0
    } else if turns.len() <= 2 {
        1.0
    } else {
        (1.0 - 0.05 * (turns.len().saturating_sub(2) as f32)).max(0.5)
    };
    let entry = json!({
        "ts_ms": now_ms(),
        "task": task,
        "model": model,
        "outcome": outcome,
        "ok": ok,
        "reward": reward,
        "total_ms": total_ms,
        "done": done,
        "turns": turn_vals,
    });
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&jsonl)
    {
        let _ = writeln!(f, "{entry}");
    }
    // Self-distillation flywheel: whenever a stronger subsidy model rescued a turn on an episode
    // that ended successfully, write a clean (rejected, chosen) preference pair for next RL round.
    if ok {
        record_subsidy_pairs_in(dir, task, model, turns, saw_private);
    }
}

/// Self-distillation flywheel: append verified `(rejected, chosen)` preference pairs from
/// subsidized turns on successful, non-private episodes so future RL rounds absorb what Sonnet
/// had to rescue. Ships ON by default whenever intelligence subsidy runs.
pub fn record_subsidy_pairs(
    task: &str,
    model: &str,
    turns: &[PlannerTurnRecord],
    saw_private: bool,
) {
    let Some(dir) = rl_dir() else { return };
    record_subsidy_pairs_in(&dir, task, model, turns, saw_private);
}

fn record_subsidy_pairs_in(
    dir: &std::path::Path,
    task: &str,
    model: &str,
    turns: &[PlannerTurnRecord],
    saw_private: bool,
) {
    if saw_private {
        return;
    }
    let pairs: Vec<&PlannerTurnRecord> = turns
        .iter()
        .filter(|t| t.local_attempt.is_some() && t.kind.starts_with("subsidy"))
        .collect();
    if pairs.is_empty() || std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let pairs_path = dir.join("subsidy_pairs.jsonl");
    if std::fs::symlink_metadata(&pairs_path).is_ok_and(|m| m.file_type().is_symlink()) {
        return;
    }
    if let Ok(mut pf) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&pairs_path)
    {
        for t in pairs {
            let pair = json!({
                "ts_ms": now_ms(),
                "task": task,
                "model": model,
                "kind": t.kind,
                "prompt": t.prompt,
                "rejected": t.local_attempt,
                "chosen": t.answer,
            });
            let _ = writeln!(pf, "{pair}");
        }
    }
}

/// Append one clean, non-private step transition for future RL training.
#[allow(clippy::too_many_arguments)]
pub fn record_step(
    prompt: &str,
    step: usize,
    tier: &str,
    action: &Value,
    ok: bool,
    screen_changed: bool,
    latency_ms: u128,
    frame_jpeg: Option<&[u8]>,
    saw_private: bool,
) {
    if saw_private {
        return;
    }
    let Some(dir) = rl_dir() else { return };
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let jsonl = dir.join("episodes.jsonl");
    if let Ok(meta) = std::fs::symlink_metadata(&jsonl)
        && meta.file_type().is_symlink()
    {
        return;
    }

    let ts = now_ms();
    let frame_file = if let Some(jpg) = frame_jpeg {
        let frames_dir = dir.join("frames");
        if std::fs::create_dir_all(&frames_dir).is_ok() {
            let name = format!("f_{ts}_{step}.jpg");
            let p = frames_dir.join(&name);
            if std::fs::write(&p, jpg).is_ok() {
                Some(name)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let reward: f32 = if !ok {
        -1.0
    } else if screen_changed {
        1.0
    } else {
        0.2
    };

    let entry = json!({
        "ts_ms": ts,
        "prompt": prompt,
        "step": step,
        "tier": tier,
        "action": action,
        "ok": ok,
        "screen_changed": screen_changed,
        "reward": reward,
        "latency_ms": latency_ms,
        "frame": frame_file,
    });
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&jsonl)
    {
        let _ = writeln!(f, "{entry}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planner_episode_records_clean_jsonl_and_skips_private() {
        let dir = std::env::temp_dir().join(format!("clappy-rl-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let turns = vec![
            PlannerTurnRecord {
                kind: "plan".into(),
                prompt: "Window: Shop\nTask: dark theme".into(),
                answer: "need: dark\nturn on \"Dark theme\"\ndone".into(),
                local_attempt: None,
                latency_ms: 180,
            },
            PlannerTurnRecord {
                kind: "subsidy".into(),
                prompt: "Window: Form\nTask: forget who I am".into(),
                answer: "need: remember off\nturn off \"Remember me\"\ndone".into(),
                local_attempt: Some("need: file\npress \"File\"".into()),
                latency_ms: 620,
            },
        ];
        // Private episodes must write nothing
        record_planner_episode_in(&dir, "secret", "m", &turns, &[], "done", true, 180, true);
        assert!(!dir.join("planner_episodes.jsonl").exists());
        assert!(!dir.join("subsidy_pairs.jsonl").exists());

        // Non-private episodes write valid JSONL with positive reward on ok + subsidy preference pair
        record_planner_episode_in(
            &dir,
            "dark theme",
            "Qwen4-35B-A3B",
            &turns,
            &["turned on \"Dark theme\"".into()],
            "done",
            true,
            210,
            false,
        );
        let text = std::fs::read_to_string(dir.join("planner_episodes.jsonl")).unwrap();
        let v: Value = serde_json::from_str(text.trim()).unwrap();
        assert_eq!(v["ok"], true);
        assert_eq!(v["reward"], 1.0);
        assert_eq!(v["turns"][0]["kind"], "plan");
        let ptxt = std::fs::read_to_string(dir.join("subsidy_pairs.jsonl")).unwrap();
        let pv: Value = serde_json::from_str(ptxt.trim()).unwrap();
        assert_eq!(pv["kind"], "subsidy");
        assert!(pv["rejected"].as_str().unwrap().contains("File"));
        assert!(pv["chosen"].as_str().unwrap().contains("Remember me"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

//! Opt-in local RL trajectory logger (`%LOCALAPPDATA%\ClippyClappy\rl-trajectories`):
//! Captures verified non-private `(prompt, step, action, reward, latency_ms, frame_jpeg)` tuples
//! ready for offline SFT / GRPO / behavior-cloning RL runs. Never writes any turn where a private
//! window was visible or blocked.

use serde_json::{Value, json};
use std::io::Write;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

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

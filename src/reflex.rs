//! Zero-model local reflexes (inspired by OpenDive):
//! Handles crisp single-intent commands (open apps, open URLs, web search, scroll, window focus,
//! common shortcuts) in ~10-30 ms with ZERO LLM tokens and ZERO network calls.

use crate::actions::Action;

#[derive(Clone, Debug, PartialEq)]
pub struct ReflexPlan {
    pub summary: String,
    pub actions: Vec<Action>,
}

/// Resolve friendly app names ("Settings", "VS Code", "Chrome") to exact Windows launch targets.
pub fn resolve_app_alias(raw: &str) -> String {
    if let Some((_, target)) = known_app_target(raw) {
        return target.to_string();
    }
    raw.to_string()
}

fn known_app_target(name: &str) -> Option<(&'static str, &'static str)> {
    match name.trim().to_ascii_lowercase().as_str() {
        "notepad" => Some(("Notepad", "notepad.exe")),
        "calculator" | "calc" => Some(("Calculator", "calc.exe")),
        "settings" | "windows settings" => Some(("Settings", "ms-settings:")),
        "explorer" | "file explorer" | "files" => Some(("File Explorer", "explorer.exe")),
        "downloads" | "downloads folder" => Some(("Downloads", "shell:Downloads")),
        "desktop" | "desktop folder" => Some(("Desktop", "shell:Desktop")),
        "documents" | "documents folder" => Some(("Documents", "shell:Personal")),
        "terminal" | "windows terminal" | "wt" => Some(("Terminal", "wt.exe")),
        "powershell" => Some(("PowerShell", "powershell.exe")),
        "cmd" | "command prompt" => Some(("Command Prompt", "cmd.exe")),
        "task manager" | "taskmgr" => Some(("Task Manager", "taskmgr.exe")),
        "paint" | "mspaint" => Some(("Paint", "mspaint.exe")),
        "chrome" | "google chrome" => Some(("Chrome", "chrome")),
        "edge" | "microsoft edge" => Some(("Edge", "msedge")),
        "firefox" => Some(("Firefox", "firefox")),
        "brave" => Some(("Brave", "brave")),
        "code" | "vscode" | "vs code" | "visual studio code" => Some(("VS Code", "code")),
        "spotify" => Some(("Spotify", "spotify:")),
        "discord" => Some(("Discord", "discord:")),
        "snipping tool" | "screenshot" => Some(("Snipping Tool", "ms-screenclip:")),
        _ => None,
    }
}

fn looks_like_domain(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() || t.contains(' ') {
        return false;
    }
    if t.starts_with("http://") || t.starts_with("https://") {
        return true;
    }
    let Some((_, tld)) = t.rsplit_once('.') else {
        return false;
    };
    matches!(
        tld.split('/').next().unwrap_or("").to_ascii_lowercase().as_str(),
        "com" | "org" | "net" | "io" | "dev" | "ai" | "gg" | "gov" | "edu" | "co" | "app" | "xyz" | "tv" | "me"
    )
}

fn encode_query(q: &str) -> String {
    let mut out = String::with_capacity(q.len() * 2);
    for b in q.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Try to resolve a simple single-step user prompt into instant local actions (zero LLM call).
/// Returns `None` for any multi-step, conditional, or ambiguous task so the vision model handles it.
pub fn try_match(prompt: &str) -> Option<ReflexPlan> {
    let raw = prompt.trim();
    if raw.is_empty() || raw.len() > 120 {
        return None;
    }
    let lower = raw
        .trim_end_matches(['.', '!', '?'])
        .trim()
        .to_ascii_lowercase();

    // Never hijack multi-step instructions ("open settings and turn on dark mode").
    for sep in [" and ", " then ", ", ", "; "] {
        if lower.contains(sep) {
            return None;
        }
    }

    // 1. Direct single-intent navigation / scroll / editing reflexes
    let simple_hotkey: Option<(&str, &str)> = match lower.as_str() {
        "new tab" | "open a new tab" | "open new tab" => Some(("Opened new tab", "ctrl+t")),
        "close tab" | "close this tab" => Some(("Closed tab", "ctrl+w")),
        "reopen tab" | "reopen closed tab" => Some(("Reopened tab", "ctrl+shift+t")),
        "refresh" | "reload" | "reload page" | "refresh page" => Some(("Refreshed", "ctrl+r")),
        "go back" | "back" => Some(("Went back", "alt+left")),
        "go forward" | "forward" => Some(("Went forward", "alt+right")),
        "copy" => Some(("Copied", "ctrl+c")),
        "paste" => Some(("Pasted", "ctrl+v")),
        "cut" => Some(("Cut", "ctrl+x")),
        "undo" => Some(("Undid", "ctrl+z")),
        "redo" => Some(("Redid", "ctrl+y")),
        "select all" => Some(("Selected all", "ctrl+a")),
        "save" | "save file" => Some(("Saved", "ctrl+s")),
        "find" | "open find" => Some(("Opened find", "ctrl+f")),
        "zoom in" => Some(("Zoomed in", "ctrl+plus")),
        "zoom out" => Some(("Zoomed out", "ctrl+minus")),
        "reset zoom" => Some(("Reset zoom", "ctrl+0")),
        "next tab" => Some(("Next tab", "ctrl+tab")),
        "previous tab" | "prev tab" => Some(("Previous tab", "ctrl+shift+tab")),
        "switch window" | "alt tab" | "next window" => Some(("Switched window", "alt+tab")),
        "snap left" | "window left" => Some(("Snapped left", "win+left")),
        "snap right" | "window right" => Some(("Snapped right", "win+right")),
        "minimize" | "minimize window" => Some(("Minimized window", "win+down")),
        "maximize" | "maximize window" => Some(("Maximized window", "win+up")),
        "show desktop" => Some(("Toggled desktop", "win+d")),
        _ => None,
    };
    if let Some((summary, combo)) = simple_hotkey {
        return Some(ReflexPlan {
            summary: summary.into(),
            actions: vec![Action::Keys {
                combo: combo.into(),
            }],
        });
    }

    // 2. Scroll reflexes
    match lower.as_str() {
        "scroll down" | "page down" => {
            return Some(ReflexPlan {
                summary: "Scrolled down".into(),
                actions: vec![Action::Scroll {
                    x: 500,
                    y: 500,
                    dy: -6,
                    dx: 0,
                    normalized: true,
                }],
            });
        }
        "scroll up" | "page up" => {
            return Some(ReflexPlan {
                summary: "Scrolled up".into(),
                actions: vec![Action::Scroll {
                    x: 500,
                    y: 500,
                    dy: 6,
                    dx: 0,
                    normalized: true,
                }],
            });
        }
        "scroll to top" | "go to top" => {
            return Some(ReflexPlan {
                summary: "Scrolled to top".into(),
                actions: vec![Action::Keys {
                    combo: "ctrl+home".into(),
                }],
            });
        }
        "scroll to bottom" | "go to bottom" => {
            return Some(ReflexPlan {
                summary: "Scrolled to bottom".into(),
                actions: vec![Action::Keys {
                    combo: "ctrl+end".into(),
                }],
            });
        }
        _ => {}
    }

    // 3. Open URL / known app
    for prefix in ["open ", "launch ", "start ", "go to ", "visit "] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            let arg = rest.trim();
            if let Some((label, target)) = known_app_target(arg) {
                return Some(ReflexPlan {
                    summary: format!("Opened {label}"),
                    actions: vec![Action::OpenApp {
                        target: target.into(),
                    }],
                });
            }
            if looks_like_domain(arg) {
                // Preserve original casing of URL path if user typed one.
                let orig_arg = raw[prefix.len()..].trim().trim_end_matches(['.', '!', '?']);
                let url = if orig_arg.starts_with("http://") || orig_arg.starts_with("https://") {
                    orig_arg.to_string()
                } else {
                    format!("https://{orig_arg}")
                };
                return Some(ReflexPlan {
                    summary: format!("Opened {url}"),
                    actions: vec![Action::OpenApp { target: url }],
                });
            }
        }
    }

    // 4. Web search reflex
    for prefix in ["search for ", "google ", "web search "] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            let q = raw[prefix.len()..].trim().trim_end_matches(['.', '!', '?']);
            if !q.is_empty() && !rest.is_empty() {
                let url = format!("https://www.google.com/search?q={}", encode_query(q));
                return Some(ReflexPlan {
                    summary: format!("Searched Google for {q:?}"),
                    actions: vec![Action::OpenApp { target: url }],
                });
            }
        }
    }

    // 5. Switch/focus window reflex
    for prefix in ["switch to ", "focus "] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            let w = raw[prefix.len()..].trim().trim_end_matches(['.', '!', '?']);
            if !w.is_empty() && !rest.is_empty() {
                return Some(ReflexPlan {
                    summary: format!("Focused {w}"),
                    actions: vec![Action::Focus {
                        window: w.to_string(),
                    }],
                });
            }
        }
    }

    None
}

/// Smart Pre-Launch Prefix Extractor:
/// For multi-step prompts like `"Open Settings and check Windows Update"` or
/// `"Go to github.com and search for rust"`, extracts the instant local launch + `wait_for`
/// step (~150 ms) and returns the remaining sub-task for the vision model, saving 2-3 VLM turns!
pub fn extract_launch_prefix(prompt: &str) -> Option<(ReflexPlan, String)> {
    let raw = prompt.trim();
    let lower = raw.to_ascii_lowercase();
    let (sep_idx, sep_len) = lower
        .find(" and then ")
        .map(|i| (i, 10))
        .or_else(|| lower.find(" then ").map(|i| (i, 6)))
        .or_else(|| lower.find(" and ").map(|i| (i, 5)))?;

    let first = raw[..sep_idx].trim();
    let rest = raw[sep_idx + sep_len..].trim();
    if first.is_empty() || rest.is_empty() {
        return None;
    }
    let first_lower = first.to_ascii_lowercase();
    for prefix in ["open ", "launch ", "start ", "go to ", "visit "] {
        if let Some(arg) = first_lower.strip_prefix(prefix) {
            let arg = arg.trim();
            if let Some((label, target)) = known_app_target(arg) {
                let mut acts = vec![Action::OpenApp {
                    target: target.into(),
                }];
                if !target.starts_with("shell:") && !target.starts_with("ms-screenclip:") {
                    acts.push(Action::WaitFor {
                        text: label.into(),
                        timeout_ms: 3_500,
                    });
                }
                return Some((
                    ReflexPlan {
                        summary: format!("Pre-launched {label}"),
                        actions: acts,
                    },
                    format!("In {label} (now open): {rest}"),
                ));
            }
            if looks_like_domain(arg) {
                let orig_arg = first[prefix.len()..].trim();
                let url = if orig_arg.starts_with("http://") || orig_arg.starts_with("https://") {
                    orig_arg.to_string()
                } else {
                    format!("https://{orig_arg}")
                };
                return Some((
                    ReflexPlan {
                        summary: format!("Pre-opened {url}"),
                        actions: vec![
                            Action::OpenApp { target: url.clone() },
                            Action::Wait { ms: 700 },
                        ],
                    },
                    format!("On {url} (now opening in browser): {rest}"),
                ));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_fast_single_step_reflexes() {
        let p = try_match("open notepad").unwrap();
        assert!(matches!(&p.actions[0], Action::OpenApp { target } if target == "notepad.exe"));

        let g = try_match("go to github.com/tutlouise").unwrap();
        assert!(matches!(&g.actions[0], Action::OpenApp { target } if target == "https://github.com/tutlouise"));

        let s = try_match("scroll down").unwrap();
        assert!(matches!(&s.actions[0], Action::Scroll { dy: -6, .. }));
    }

    #[test]
    fn leaves_multistep_prompts_to_the_model() {
        assert!(try_match("open settings and turn on dark mode").is_none());
        assert!(try_match("click the blue submit button").is_none());
    }

    #[test]
    fn extracts_prelaunch_prefix_for_multistep_tasks() {
        let (plan, rest) = extract_launch_prefix("Open Settings and check Windows Update").unwrap();
        assert!(matches!(&plan.actions[0], Action::OpenApp { target } if target == "ms-settings:"));
        assert!(matches!(&plan.actions[1], Action::WaitFor { text, .. } if text == "Settings"));
        assert!(rest.contains("check Windows Update"));
    }
}

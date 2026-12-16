//! Fast local agent / terminal / active-window inspector (<40 ms extraction, zero screenshots):
//! - Resolves target window (explicit HWND, foreground, pre-composer foreground, or cursor window)
//! - Refuses private windows strictly via `PrivacyGuard` (password managers, vault windows)
//! - Scans Toolhelp32 process tree descendants to detect active CLIs (codex, claude, agy, cargo, etc.)
//! - Extracts exact lossless terminal/app text via UIA `TextPattern` -> UIA text tree -> local Windows OCR
//! - Formats a compact ~2,400-char tail snapshot for a <700 ms text-only TLDR.

use std::collections::{HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, HWND, POINT};
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
use windows::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW, TH32CS_SNAPPROCESS,
};
use windows::Win32::System::Threading::GetCurrentProcessId;
use windows::Win32::UI::Accessibility::*;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{BOOL, Interface};

use crate::capture::{Rect, grab_window_print};
use crate::ground::{list_windows, read_ocr_lines, window_class, window_text};
use crate::privacy::{PrivacyGuard, pid_of};

/// Compact snapshot of what an agent, terminal, or active window is doing right now.
#[derive(Clone, Debug)]
pub struct AgentSnapshot {
    pub hwnd: isize,
    pub pid: u32,
    pub process: String,
    pub title: String,
    pub children: Vec<String>,
    pub detected_agent: Option<String>,
    pub text: String,
    pub source: &'static str,
    pub extract_ms: u128,
}

impl AgentSnapshot {
    /// Build a tight, high-signal user message for the fast text-only TLDR model.
    pub fn to_tldr_prompt(&self, user_question: &str) -> String {
        let mut header = format!("Window: {} ({})", self.title, self.process);
        if let Some(agent) = &self.detected_agent {
            header.push_str(&format!("\nDetected agent/tool: {agent}"));
        }
        if !self.children.is_empty() {
            let shown: Vec<&str> = self.children.iter().take(10).map(String::as_str).collect();
            header.push_str(&format!("\nRunning child processes: {}", shown.join(", ")));
        }
        let body = if self.text.trim().is_empty() {
            "(no readable text extracted)".to_string()
        } else {
            self.text.clone()
        };
        format!(
            "{header}\nRecent visible output (tail):\n---\n{body}\n---\nUser asked: {user_question}"
        )
    }
}

/// Tail-slice `s` to at most `max_chars` characters, preferring a clean newline boundary and
/// collapsing noisy empty runs so token budget goes to the newest agent output.
pub fn compact_tail(raw: &str, max_chars: usize) -> String {
    let mut lines: Vec<&str> = Vec::new();
    let mut blank_run = 0usize;
    for line in raw.lines() {
        let trimmed = line.trim_end();
        if trimmed.trim().is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !lines.is_empty() {
                lines.push("");
            }
        } else {
            blank_run = 0;
            lines.push(trimmed);
        }
    }
    while lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    let joined = lines.join("\n");
    let count = joined.chars().count();
    if count <= max_chars {
        return joined;
    }
    let skip = count - max_chars;
    let byte_start = joined
        .char_indices()
        .nth(skip)
        .map(|(i, _)| i)
        .unwrap_or(0);
    let tail = &joined[byte_start..];
    if let Some(nl) = tail.find('\n')
        && nl < 160
        && nl + 1 < tail.len()
    {
        return tail[nl + 1..].to_string();
    }
    tail.to_string()
}

/// Detect which coding agent or build tool is active from process tree, window title, and text.
pub fn detect_agent_kind(
    process: &str,
    title: &str,
    children: &[String],
    text: &str,
) -> Option<String> {
    let mut haystack = Vec::new();
    haystack.push(process.to_ascii_lowercase());
    for c in children {
        haystack.push(c.to_ascii_lowercase());
    }
    let title_low = title.to_ascii_lowercase();
    let text_tail: String = text
        .chars()
        .rev()
        .take(900)
        .collect::<String>()
        .chars()
        .rev()
        .collect::<String>()
        .to_ascii_lowercase();

    let has_proc = |needle: &str| haystack.iter().any(|p| p.contains(needle));

    if has_proc("codex") || title_low.contains("codex") || text_tail.contains("openai codex") || text_tail.contains("codex>") {
        return Some("Codex".into());
    }
    if has_proc("claude") || title_low.contains("claude") || text_tail.contains("claude code") || text_tail.contains("anthropic") {
        return Some("Claude Code".into());
    }
    if has_proc("agy") || has_proc("antigravity") || title_low.contains("antigravity") || title_low.contains("agy") {
        return Some("Antigravity (agy)".into());
    }
    if has_proc("opencode") || title_low.contains("opencode") {
        return Some("OpenCode".into());
    }
    if has_proc("aider") || title_low.contains("aider") {
        return Some("Aider".into());
    }
    if has_proc("gemini") || title_low.contains("gemini cli") {
        return Some("Gemini CLI".into());
    }
    if has_proc("cursor") || title_low.contains("cursor") {
        return Some("Cursor".into());
    }
    if has_proc("cargo") || has_proc("rustc") {
        return Some("Cargo / Rust build".into());
    }
    if has_proc("pytest") || has_proc("python") {
        return Some("Python".into());
    }
    if has_proc("npm") || has_proc("node") || has_proc("vite") {
        return Some("Node / npm".into());
    }
    if has_proc("git") {
        return Some("Git".into());
    }
    if has_proc("powershell") || has_proc("pwsh") || has_proc("windowsterminal") || has_proc("cmd.exe") {
        return Some("Terminal".into());
    }
    None
}

/// Pure-Rust instant fallback summary (used when no LLM is reachable or for fast offline status).
pub fn heuristic_tldr(snap: &AgentSnapshot) -> String {
    let fallback_who = if snap.title.is_empty() {
        snap.process.as_str()
    } else {
        snap.title.as_str()
    };
    let who = snap
        .detected_agent
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_who);
    let lines: Vec<&str> = snap
        .text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.is_empty() {
        return format!("Idle: {who} is open ({}).", snap.title);
    }
    let tail_joined = lines
        .iter()
        .rev()
        .take(12)
        .copied()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join(" | ");
    let low = tail_joined.to_ascii_lowercase();

    let state = if low.contains("do you want to")
        || low.contains("[y/n]")
        || low.contains("(y/n)")
        || low.contains("allow ")
        || low.contains("approve")
        || low.contains("press enter")
        || low.contains("waiting for input")
    {
        "Waiting for you"
    } else if low.contains("error[e")
        || low.contains("traceback")
        || low.contains("panicked at")
        || low.contains("failed")
        || low.contains("error:")
    {
        "Error"
    } else if low.contains("compiling ")
        || low.contains("running ")
        || low.contains("thinking")
        || low.contains("searching")
        || low.contains("reading ")
        || low.contains("editing ")
        || low.contains("building")
    {
        "Working"
    } else if low.contains("test result: ok")
        || low.contains("finished ")
        || low.contains("built in ")
        || low.contains("committed")
        || low.contains("done")
    {
        "Done"
    } else {
        "Working"
    };

    // Pick the most informative recent line (skip pure prompt/divider lines).
    let headline = lines
        .iter()
        .rev()
        .find(|l| {
            let t = l.trim();
            t.len() >= 8
                && !t.chars().all(|c| matches!(c, '-' | '=' | '_' | '─' | '━' | ' ' | '>' | '$' | '❯'))
        })
        .copied()
        .unwrap_or(lines[lines.len() - 1]);
    let snippet: String = headline.chars().take(140).collect();
    format!("{state}: {who} — {snippet}")
}

fn process_tree_snapshot() -> (HashMap<u32, String>, HashMap<u32, Vec<u32>>) {
    let mut names: HashMap<u32, String> = HashMap::new();
    let mut children: HashMap<u32, Vec<u32>> = HashMap::new();
    unsafe {
        let Ok(snap) = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) else {
            return (names, children);
        };
        let mut pe = PROCESSENTRY32W {
            dwSize: size_of::<PROCESSENTRY32W>() as u32,
            ..Default::default()
        };
        if Process32FirstW(snap, &mut pe).is_ok() {
            loop {
                let end = pe
                    .szExeFile
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(pe.szExeFile.len());
                let exe = String::from_utf16_lossy(&pe.szExeFile[..end]);
                names.insert(pe.th32ProcessID, exe);
                if pe.th32ParentProcessID != 0 && pe.th32ParentProcessID != pe.th32ProcessID {
                    children
                        .entry(pe.th32ParentProcessID)
                        .or_default()
                        .push(pe.th32ProcessID);
                }
                if Process32NextW(snap, &mut pe).is_err() {
                    break;
                }
            }
        }
        let _ = CloseHandle(snap);
    }
    (names, children)
}

fn collect_descendants(
    root_pid: u32,
    names: &HashMap<u32, String>,
    children_map: &HashMap<u32, Vec<u32>>,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen_pids = HashSet::new();
    let mut seen_names = HashSet::new();
    let mut q: VecDeque<(u32, u8)> = VecDeque::new();
    seen_pids.insert(root_pid);
    q.push_back((root_pid, 0));

    while let Some((pid, depth)) = q.pop_front() {
        if depth >= 6 {
            continue;
        }
        if let Some(kids) = children_map.get(&pid) {
            for &kid in kids {
                if !seen_pids.insert(kid) {
                    continue;
                }
                if let Some(name) = names.get(&kid) {
                    let low = name.to_ascii_lowercase();
                    if low != "conhost.exe"
                        && low != "openconsole.exe"
                        && seen_names.insert(low)
                    {
                        out.push(name.clone());
                    }
                }
                q.push_back((kid, depth + 1));
            }
        }
    }
    out
}

/// Resolve the window to inspect:
/// 1. Explicit HWND (`--inspect-hwnd` from Click to Do / RPC)
/// 2. Current foreground window (if not Clippy Clappy itself)
/// 3. Pre-composer foreground HWND (saved right before `Ctrl+Alt+Space` opened!)
/// 4. Non-private window under the mouse cursor
/// 5. Top visible non-private window.
pub fn resolve_target_hwnd(
    explicit_hwnd: Option<isize>,
    last_external_hwnd: isize,
    extra_private: &[String],
) -> Result<HWND, String> {
    let my_pid = unsafe { GetCurrentProcessId() };
    let mut pg = PrivacyGuard::new(extra_private.to_vec());

    let normalize = |raw: isize| -> Option<HWND> {
        if raw == 0 {
            return None;
        }
        let h = HWND(raw as *mut _);
        if !unsafe { IsWindow(Some(h)) }.as_bool() || !unsafe { IsWindowVisible(h) }.as_bool() {
            return None;
        }
        let root = unsafe { GetAncestor(h, GA_ROOT) };
        let candidate = if root.0.is_null() { h } else { root };
        if pid_of(candidate) == my_pid {
            return None;
        }
        Some(candidate)
    };

    if let Some(raw) = explicit_hwnd {
        let Some(h) = normalize(raw) else {
            return Err("Target window is no longer open.".into());
        };
        if pg.is_hwnd_private(h) {
            return Err("refused: target window is private".into());
        }
        return Ok(h);
    }

    let fg = unsafe { GetForegroundWindow() };
    if !fg.0.is_null() {
        let fg_root = unsafe { GetAncestor(fg, GA_ROOT) };
        let fg_h = if fg_root.0.is_null() { fg } else { fg_root };
        if pid_of(fg_h) != my_pid {
            if pg.is_hwnd_private(fg_h) {
                return Err("refused: foreground window is private".into());
            }
            return Ok(fg_h);
        }
    }

    if let Some(h) = normalize(last_external_hwnd) {
        if pg.is_hwnd_private(h) {
            return Err("refused: target window is private".into());
        }
        return Ok(h);
    }

    let mut pt = POINT::default();
    if unsafe { GetCursorPos(&mut pt) }.is_ok() {
        let under = unsafe { WindowFromPoint(pt) };
        if let Some(h) = normalize(under.0 as isize) {
            if pg.is_hwnd_private(h) {
                return Err("refused: window under cursor is private".into());
            }
            return Ok(h);
        }
    }

    if let Some(top) = list_windows(extra_private)
        .into_iter()
        .find(|w| w.pid != my_pid)
    {
        return Ok(top.h());
    }

    Err("No readable application window found.".into())
}

/// Extract exact lossless text from `hwnd` via UIA `TextPattern` -> UIA text tree -> Windows OCR.
#[allow(non_upper_case_globals)]
fn read_window_text(hwnd: HWND, extra_private: &[String]) -> (String, &'static str) {
    let deadline = Instant::now() + Duration::from_millis(250);
    let mut best_text_pattern = String::new();
    let mut tree_chunks: Vec<String> = Vec::new();
    let mut seen_chunks: HashSet<String> = HashSet::new();

    unsafe {
        if let Ok(uia) =
            CoCreateInstance::<_, IUIAutomation>(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
        {
            if let Ok(u3) = uia.cast::<IUIAutomation3>() {
                let _ = u3.SetAutoSetFocus(false);
            }
            if let Ok(root) = uia.ElementFromHandle(hwnd)
                && let Ok(walker) = uia.ControlViewWalker()
            {
                let mut q: VecDeque<(IUIAutomationElement, u8)> = VecDeque::new();
                q.push_back((root, 0));
                let mut visited = 0usize;

                while let Some((node, depth)) = q.pop_front() {
                    if visited >= 160 || Instant::now() >= deadline {
                        break;
                    }
                    visited += 1;

                    if depth > 0 {
                        if node.CurrentIsPassword().map_or(true, |b| b.as_bool()) {
                            continue;
                        }
                        if node.CurrentIsOffscreen().unwrap_or(BOOL(0)).as_bool() {
                            continue;
                        }

                        // Pass 1: Lossless IUIAutomationTextPattern (Windows Terminal, PowerShell,
                        // conhost, VS Code terminal, editors, chat docs).
                        if let Ok(pat) = node
                            .GetCurrentPatternAs::<IUIAutomationTextPattern>(UIA_TextPatternId)
                            && let Ok(range) = pat.DocumentRange()
                            && let Ok(bstr) = range.GetText(-1)
                        {
                            let txt = bstr.to_string();
                            let trimmed_len = txt.trim().len();
                            if trimmed_len > best_text_pattern.trim().len() {
                                best_text_pattern = txt;
                                if trimmed_len >= 200 {
                                    break;
                                }
                            }
                        }

                        // Pass 2: ValuePattern + visible text nodes fallback.
                        if let Ok(ctype) = node.CurrentControlType() {
                            let is_text_node = matches!(
                                ctype,
                                UIA_TextControlTypeId
                                    | UIA_DocumentControlTypeId
                                    | UIA_EditControlTypeId
                                    | UIA_ListItemControlTypeId
                                    | UIA_DataItemControlTypeId
                            );
                            if is_text_node {
                                if let Ok(vpat) = node
                                    .GetCurrentPatternAs::<IUIAutomationValuePattern>(
                                        UIA_ValuePatternId,
                                    )
                                    && let Ok(val) = vpat.CurrentValue()
                                {
                                    let t = val.to_string();
                                    let tr = t.trim();
                                    if tr.len() >= 3 && seen_chunks.insert(tr.to_string()) {
                                        tree_chunks.push(tr.to_string());
                                    }
                                }
                                if let Ok(name) = node.CurrentName() {
                                    let t = name.to_string();
                                    let tr = t.trim();
                                    if tr.len() >= 3 && seen_chunks.insert(tr.to_string()) {
                                        tree_chunks.push(tr.to_string());
                                    }
                                }
                            }
                        }
                    }

                    if depth < 8
                        && let Ok(mut child) = walker.GetFirstChildElement(&node)
                    {
                        let mut sibs = 0usize;
                        loop {
                            q.push_back((child.clone(), depth + 1));
                            sibs += 1;
                            if sibs >= 40 || Instant::now() >= deadline {
                                break;
                            }
                            let Ok(next) = walker.GetNextSiblingElement(&child) else {
                                break;
                            };
                            child = next;
                        }
                    }
                }
            }
        }
    }

    let tp_clean = compact_tail(&best_text_pattern, 1_050);
    if tp_clean.chars().count() >= 60 {
        return (tp_clean, "uia-text");
    }

    let tree_joined = compact_tail(&tree_chunks.join("\n"), 1_050);
    if tree_joined.chars().count() >= 60 {
        return (tree_joined, "uia-tree");
    }

    // Pass 3: Local Windows Media OCR fallback on PrintWindow capture (private rects blacked out).
    let mut pg = PrivacyGuard::new(extra_private.to_vec());
    if let Ok((mut img, rect)) = grab_window_print(hwnd) {
        pg.mask_image(&mut img, rect);
        let lines = read_ocr_lines(&img, Rect::new(0, 0, img.w as i32, img.h as i32));
        let ocr_text = compact_tail(&lines.join("\n"), 1_050);
        if !ocr_text.trim().is_empty() {
            return (ocr_text, "ocr");
        }
    }

    if !tp_clean.is_empty() {
        (tp_clean, "uia-text")
    } else if !tree_joined.is_empty() {
        (tree_joined, "uia-tree")
    } else {
        (String::new(), "title-only")
    }
}

/// Inspect a running agent / terminal / application window without taking a VLM screenshot.
pub fn inspect_window(
    explicit_hwnd: Option<isize>,
    last_external_hwnd: isize,
    extra_private: &[String],
) -> Result<AgentSnapshot, String> {
    let t0 = Instant::now();
    let hwnd = resolve_target_hwnd(explicit_hwnd, last_external_hwnd, extra_private)?;
    let pid = pid_of(hwnd);
    let title = window_text(hwnd);
    let _cls = window_class(hwnd);
    let (names, child_map) = process_tree_snapshot();
    let process = names.get(&pid).cloned().unwrap_or_default();
    let children = collect_descendants(pid, &names, &child_map);
    let (text, source) = read_window_text(hwnd, extra_private);
    let detected_agent = detect_agent_kind(&process, &title, &children, &text);
    Ok(AgentSnapshot {
        hwnd: hwnd.0 as isize,
        pid,
        process,
        title,
        children,
        detected_agent,
        text,
        source,
        extract_ms: t0.elapsed().as_millis(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_tail_keeps_newest_lines_on_utf8_boundaries() {
        let mut s = String::new();
        for i in 0..80 {
            s.push_str(&format!("line-{i:02} — compiling crate αβγ\n\n\n"));
        }
        let out = compact_tail(&s, 220);
        assert!(out.chars().count() <= 220);
        assert!(out.contains("line-79"));
        assert!(!out.contains("\n\n\n"));
    }

    #[test]
    fn detects_agents_and_states_from_process_and_terminal_tail() {
        let children = vec!["pwsh.exe".into(), "codex.exe".into()];
        let agent = detect_agent_kind(
            "WindowsTerminal.exe",
            "PowerShell",
            &children,
            "Working on refactor\nRunning cargo test -p sv-clicktodo",
        );
        assert_eq!(agent.as_deref(), Some("Codex"));

        let snap = AgentSnapshot {
            hwnd: 1,
            pid: 42,
            process: "WindowsTerminal.exe".into(),
            title: "PowerShell".into(),
            children,
            detected_agent: agent,
            text: "Editing session.rs\nAllow Codex to run `cargo test`? [y/N]".into(),
            source: "uia-text",
            extract_ms: 9,
        };
        let tldr = heuristic_tldr(&snap);
        assert!(tldr.starts_with("Waiting for you: Codex"), "{tldr}");
    }
}

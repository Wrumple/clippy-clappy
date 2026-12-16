//! Zero-model local reflexes (inspired by OpenDive):
//! Handles crisp single-intent commands (open apps, open URLs, web search, scroll, window focus,
//! common shortcuts) in ~10-30 ms with ZERO LLM tokens and ZERO network calls.

use crate::actions::Action;

#[derive(Clone, Debug, PartialEq)]
pub struct ReflexPlan {
    pub summary: String,
    pub actions: Vec<Action>,
}

/// High-level conversational vs desktop-action routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Intent {
    /// Desktop action (reflex, UIA click, or GUI-Owl computer use).
    Action,
    /// Fast text-only inspection + TLDR of the active agent, terminal, or window (<40ms extract + ~500ms LLM).
    InspectActive,
    /// Question about what is currently on the screen (1-frame conversational Q&A, no clicking).
    VisualQuestion,
    /// Pure conversational chat / general Q&A (text-only ~300 ms, zero image tokens).
    Chat,
}

/// Strip natural spoken fillers ("hey clippy", "can you please", "for me", "right now") so
/// conversational speech hits <5 ms reflexes instead of falling through to slow vision turns.
pub fn strip_conversational_wrappers(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    const PREFIXES: &[&str] = &[
        "hey clippy clappy",
        "hey clippy",
        "hey clappy",
        "hi clippy",
        "ok clippy",
        "okay clippy",
        "clippy clappy",
        "clippy",
        "clappy",
        "hey",
        "please",
        "can you please",
        "could you please",
        "would you please",
        "can you",
        "could you",
        "would you",
        "will you",
        "go ahead and",
        "just",
        "now",
    ];
    loop {
        let low = s.to_ascii_lowercase();
        let mut matched = false;
        for p in PREFIXES {
            if let Some(rest) = low.strip_prefix(p)
                && rest.chars().next().is_some_and(|c| c.is_whitespace() || c == ',' || c == ':')
            {
                s = s[p.len()..]
                    .trim_start_matches(|c: char| c.is_whitespace() || c == ',' || c == ':')
                    .to_string();
                matched = true;
                break;
            }
        }
        if !matched {
            break;
        }
    }
    const SUFFIXES: &[&str] = &[
        "for me please",
        "for me",
        "right now",
        "real quick",
        "please",
        "thanks",
        "thank you",
    ];
    loop {
        let trimmed = s.trim_end_matches(['.', '!', '?']).trim();
        let low = trimmed.to_ascii_lowercase();
        let mut matched = false;
        for suf in SUFFIXES {
            if let Some(head) = low.strip_suffix(suf)
                && head.ends_with(|c: char| c.is_whitespace() || c == ',')
            {
                s = trimmed[..head.len()]
                    .trim_end_matches(|c: char| c.is_whitespace() || c == ',')
                    .to_string();
                matched = true;
                break;
            }
        }
        if !matched {
            break;
        }
    }
    s
}

/// Classify whether a spoken/typed message is pure conversational chat (~300 ms text-only),
/// a visual question about the screen (1-shot frame answer, no clicking), or a desktop action.
pub fn classify_intent(prompt: &str) -> Intent {
    if try_match(prompt).is_some()
        || extract_launch_prefix(prompt).is_some()
        || try_direct_click_target(prompt).is_some()
    {
        return Intent::Action;
    }
    let clean = strip_conversational_wrappers(prompt);
    let low = clean
        .trim_end_matches(['.', '!', '?'])
        .trim()
        .to_ascii_lowercase();
    if low.is_empty() {
        return Intent::Chat;
    }

    // Fast active agent / terminal / window TLDR inspection (UIA TextPattern + process tree, zero ViT!).
    const INSPECT_EXACT: &[&str] = &[
        "tldr",
        "tl;dr",
        "tldr this",
        "tl;dr this",
        "status",
        "agent status",
        "what's it doing",
        "whats it doing",
        "what is it doing",
        "what's this doing",
        "whats this doing",
        "what is this doing",
    ];
    if INSPECT_EXACT.contains(&low.as_str()) {
        return Intent::InspectActive;
    }
    const INSPECT_CUES: &[&str] = &[
        "this agent doing",
        "the agent doing",
        "agent working on",
        "is it working on",
        "it's working on",
        "is this working on",
        "this terminal doing",
        "the terminal doing",
        "this window doing",
        "codex doing",
        "claude doing",
        "agy doing",
        "antigravity doing",
        "opencode doing",
        "aider doing",
        "codex working on",
        "claude working on",
        "agy working on",
        "what is this running",
        "what's this running",
        "whats this running",
        "what's running here",
        "whats running here",
        "summarize this agent",
        "summarize this terminal",
        "summarize what this",
        "tldr of this",
        "tldr for this",
        "give me a tldr",
        "status of this agent",
        "status of the agent",
        "what's this agent",
        "whats this agent",
        "what is this agent",
    ];
    if INSPECT_CUES.iter().any(|c| low.contains(c)) {
        return Intent::InspectActive;
    }

    // Visual screen questions (answer conversationally with a screenshot, never click).
    const VISUAL_CUES: &[&str] = &[
        "on my screen",
        "on the screen",
        "am i looking at",
        "what is this",
        "what's this",
        "whats this",
        "what does this say",
        "what does it say",
        "read this",
        "read the screen",
        "summarize this",
        "explain this error",
        "explain this page",
        "what error is",
        "describe my screen",
        "describe the screen",
        "see my screen",
        "look at my screen",
        "can you see",
    ];
    if VISUAL_CUES.iter().any(|c| low.contains(c)) {
        return Intent::VisualQuestion;
    }

    // Explicit desktop action verbs always stay Action.
    const ACTION_VERBS: &[&str] = &[
        "click ", "double click ", "right click ", "tap ", "press ", "hit ", "type ", "enter ",
        "scroll ", "drag ", "move ", "open ", "launch ", "start ", "close ", "switch ", "focus ",
        "go to ", "visit ", "navigate ", "search ", "select ", "toggle ", "turn on ", "turn off ",
        "enable ", "disable ", "mute", "unmute", "minimize", "maximize", "copy", "paste", "undo",
        "redo", "save", "download ", "install ", "play ", "pause", "annotate ", "highlight ",
        "draw ", "circle ",
    ];
    if ACTION_VERBS.iter().any(|v| low.starts_with(v) || low == v.trim()) {
        return Intent::Action;
    }

    // Conversational greetings, thanks, and general questions (text-only ~300 ms!).
    const CHAT_EXACT: &[&str] = &[
        "hi", "hello", "hey", "yo", "sup", "thanks", "thank you", "cool", "nice", "awesome",
        "good morning", "good afternoon", "good evening", "how are you", "who are you",
        "what can you do", "are you there", "you there",
    ];
    if CHAT_EXACT.contains(&low.as_str()) {
        return Intent::Chat;
    }
    const CHAT_STARTS: &[&str] = &[
        "what ", "what's ", "whats ", "who ", "why ", "how ", "when ", "where ", "explain ",
        "tell me ", "can we ", "do you ", "is ", "are ", "could ", "should ", "define ",
        "write a ", "give me ", "help me understand ",
    ];
    if CHAT_STARTS.iter().any(|p| low.starts_with(p)) || prompt.trim_end().ends_with('?') {
        return Intent::Chat;
    }
    Intent::Action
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
        "store" | "microsoft store" => Some(("Microsoft Store", "ms-windows-store:")),
        "clock" | "timer" | "alarm" => Some(("Clock", "ms-clock:")),
        "photos" => Some(("Photos", "ms-photos:")),
        "steam" => Some(("Steam", "steam:")),
        "obsidian" => Some(("Obsidian", "obsidian:")),
        _ => None,
    }
}

/// Popular websites matched without requiring `.com` (instant ~15 ms launch, zero LLM tokens).
fn known_site_url(name: &str) -> Option<(&'static str, &'static str)> {
    match name.trim().to_ascii_lowercase().as_str() {
        "youtube" | "yt" => Some(("YouTube", "https://www.youtube.com")),
        "google" => Some(("Google", "https://www.google.com")),
        "gmail" => Some(("Gmail", "https://mail.google.com")),
        "github" | "gh" => Some(("GitHub", "https://github.com")),
        "reddit" => Some(("Reddit", "https://www.reddit.com")),
        "twitch" => Some(("Twitch", "https://www.twitch.tv")),
        "netflix" => Some(("Netflix", "https://www.netflix.com")),
        "amazon" => Some(("Amazon", "https://www.amazon.com")),
        "twitter" | "x" => Some(("X", "https://x.com")),
        "chatgpt" => Some(("ChatGPT", "https://chatgpt.com")),
        "claude" => Some(("Claude", "https://claude.ai")),
        "perplexity" => Some(("Perplexity", "https://www.perplexity.ai")),
        "wikipedia" | "wiki" => Some(("Wikipedia", "https://en.wikipedia.org")),
        "maps" | "google maps" => Some(("Google Maps", "https://maps.google.com")),
        "drive" | "google drive" => Some(("Google Drive", "https://drive.google.com")),
        "docs" | "google docs" => Some(("Google Docs", "https://docs.google.com")),
        "sheets" | "google sheets" => Some(("Google Sheets", "https://sheets.google.com")),
        "calendar" | "google calendar" => Some(("Google Calendar", "https://calendar.google.com")),
        "outlook" => Some(("Outlook", "https://outlook.live.com")),
        "hacker news" | "hn" => Some(("Hacker News", "https://news.ycombinator.com")),
        "stackoverflow" | "stack overflow" => Some(("Stack Overflow", "https://stackoverflow.com")),
        "linkedin" => Some(("LinkedIn", "https://www.linkedin.com")),
        "instagram" | "ig" => Some(("Instagram", "https://www.instagram.com")),
        "tiktok" => Some(("TikTok", "https://www.tiktok.com")),
        "facebook" | "fb" => Some(("Facebook", "https://www.facebook.com")),
        "whatsapp" => Some(("WhatsApp", "https://web.whatsapp.com")),
        "slack" => Some(("Slack", "https://app.slack.com")),
        "notion" => Some(("Notion", "https://www.notion.so")),
        "figma" => Some(("Figma", "https://www.figma.com")),
        "linear" => Some(("Linear", "https://linear.app")),
        "vercel" => Some(("Vercel", "https://vercel.com")),
        "huggingface" | "hf" | "hugging face" => Some(("Hugging Face", "https://huggingface.co")),
        "polymarket" => Some(("Polymarket", "https://polymarket.com")),
        "weather" => Some(("Weather", "https://www.weather.gov")),
        "news" | "google news" => Some(("Google News", "https://news.google.com")),
        _ => None,
    }
}

/// Returns true if `target` is in the built-in safe application / URI allowlist.
pub fn is_allowlisted_app_target(target: &str) -> bool {
    let t = target.trim().to_ascii_lowercase();
    matches!(
        t.as_str(),
        "notepad.exe"
            | "calc.exe"
            | "ms-settings:"
            | "explorer.exe"
            | "shell:downloads"
            | "shell:desktop"
            | "shell:personal"
            | "wt.exe"
            | "taskmgr.exe"
            | "mspaint.exe"
            | "chrome"
            | "msedge"
            | "firefox"
            | "brave"
            | "code"
            | "spotify:"
            | "discord:"
            | "ms-screenclip:"
            | "ms-windows-store:"
            | "ms-clock:"
            | "ms-photos:"
            | "steam:"
            | "obsidian:"
    )
}

/// Validates a safe `http://` or `https://` URL (no control chars, quotes, whitespace, or cmd metachars).
pub fn is_safe_http_url(url: &str) -> bool {
    let t = url.trim();
    let lower = t.to_ascii_lowercase();
    if !(lower.starts_with("http://") || lower.starts_with("https://")) {
        return false;
    }
    if t.len() > 2048 {
        return false;
    }
    !t.bytes().any(|b| b <= 0x20 || b == 0x7F || matches!(b, b'"' | b'<' | b'>' | b'|' | b'^' | b'`'))
}

fn looks_like_domain(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty()
        || t.bytes().any(|b| {
            b <= 0x20 || b == 0x7F || matches!(b, b'"' | b'<' | b'>' | b'|' | b'^' | b'`' | b'&' | b';')
        })
    {
        return false;
    }
    let lower = t.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return is_safe_http_url(t);
    }
    let host_part = t.split('/').next().unwrap_or(t);
    let Some((_, tld)) = host_part.rsplit_once('.') else {
        return false;
    };
    matches!(
        tld.to_ascii_lowercase().as_str(),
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
    let stripped = strip_conversational_wrappers(prompt);
    let raw = stripped.trim();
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
        "close window" | "close app" => Some(("Closed window", "alt+f4")),
        "mute" | "unmute" | "toggle mute" => Some(("Toggled mute", "volumemute")),
        "volume up" | "louder" => Some(("Volume up", "volumeup")),
        "volume down" | "quieter" => Some(("Volume down", "volumedown")),
        "play" | "pause" | "play pause" | "resume media" | "pause media" => {
            Some(("Toggled playback", "mediaplay"))
        }
        "next track" | "next song" | "skip track" => Some(("Next track", "medianext")),
        "previous track" | "prev track" | "previous song" => Some(("Previous track", "mediaprev")),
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

    // 3. Open URL / known app / popular site (without needing `.com`!)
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
            if let Some((label, url)) = known_site_url(arg) {
                return Some(ReflexPlan {
                    summary: format!("Opened {label}"),
                    actions: vec![Action::OpenApp {
                        target: url.into(),
                    }],
                });
            }
            if looks_like_domain(arg) {
                // Preserve original casing of URL path if user typed one.
                let orig_arg = raw[prefix.len()..].trim().trim_end_matches(['.', '!', '?']);
                let orig_lower = orig_arg.to_ascii_lowercase();
                let url = if orig_lower.starts_with("http://") || orig_lower.starts_with("https://") {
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

    // 4. Direct site search reflexes (`search youtube for ...`, `youtube ...`, `google ...`, etc.)
    const SITE_SEARCHES: &[(&str, &str, &str)] = &[
        ("search youtube for ", "YouTube", "https://www.youtube.com/results?search_query="),
        ("youtube search ", "YouTube", "https://www.youtube.com/results?search_query="),
        ("youtube ", "YouTube", "https://www.youtube.com/results?search_query="),
        ("search reddit for ", "Reddit", "https://www.reddit.com/search/?q="),
        ("reddit ", "Reddit", "https://www.reddit.com/search/?q="),
        ("search github for ", "GitHub", "https://github.com/search?q="),
        ("github ", "GitHub", "https://github.com/search?q="),
        ("search amazon for ", "Amazon", "https://www.amazon.com/s?k="),
        ("amazon ", "Amazon", "https://www.amazon.com/s?k="),
        ("search wikipedia for ", "Wikipedia", "https://en.wikipedia.org/w/index.php?search="),
        ("wikipedia ", "Wikipedia", "https://en.wikipedia.org/w/index.php?search="),
        ("search maps for ", "Google Maps", "https://www.google.com/maps/search/"),
        ("search for ", "Google", "https://www.google.com/search?q="),
        ("google ", "Google", "https://www.google.com/search?q="),
        ("web search ", "Google", "https://www.google.com/search?q="),
    ];
    for (prefix, site, base) in SITE_SEARCHES {
        if let Some(rest) = lower.strip_prefix(prefix) {
            let q = raw[prefix.len()..].trim().trim_end_matches(['.', '!', '?']);
            if !q.is_empty() && !rest.is_empty() {
                let url = format!("{base}{}", encode_query(q));
                return Some(ReflexPlan {
                    summary: format!("Searched {site} for {q:?}"),
                    actions: vec![Action::OpenApp { target: url }],
                });
            }
        }
    }
    if let Some(rest) = lower.strip_prefix("play ")
        && let Some(idx) = rest.rfind(" on youtube")
    {
        let q = raw[5..5 + idx].trim();
        if !q.is_empty() {
            let url = format!("https://www.youtube.com/results?search_query={}", encode_query(q));
            return Some(ReflexPlan {
                summary: format!("Searched YouTube for {q:?}"),
                actions: vec![Action::OpenApp { target: url }],
            });
        }
    }

    // 5. Direct typing & key-combo reflexes (~10 ms, zero model tokens)
    if let Some(rest) = lower.strip_prefix("type ")
        && !rest.trim().is_empty()
    {
        let text = raw[5..].trim().trim_matches('"').to_string();
        if !text.is_empty() {
            return Some(ReflexPlan {
                summary: format!("Typed {text:?}"),
                actions: vec![Action::Type { text }],
            });
        }
    }
    for prefix in ["press ", "hit "] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            let combo = rest.trim().replace(' ', "+");
            if crate::actions::is_valid_key_combo(&combo) {
                return Some(ReflexPlan {
                    summary: format!("Pressed {combo}"),
                    actions: vec![Action::Keys { combo }],
                });
            }
        }
    }

    // 6. Switch/focus window reflex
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
    let stripped = strip_conversational_wrappers(prompt);
    let raw = stripped.trim();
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
            if let Some((label, url)) = known_site_url(arg) {
                return Some((
                    ReflexPlan {
                        summary: format!("Pre-opened {label}"),
                        actions: vec![
                            Action::OpenApp { target: url.into() },
                            Action::Wait { ms: 700 },
                        ],
                    },
                    format!("On {label} ({url}, now opening in browser): {rest}"),
                ));
            }
            if looks_like_domain(arg) {
                let orig_arg = first[prefix.len()..].trim();
                let orig_lower = orig_arg.to_ascii_lowercase();
                let url = if orig_lower.starts_with("http://") || orig_lower.starts_with("https://") {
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

/// Extract a crisp direct UIA click target for Tier-0 ~25 ms clicks (`"click Settings"`,
/// `"click Sign in"`, `"tap New tab"`), skipping visual/spatial descriptions so those go to AI.
pub fn try_direct_click_target(prompt: &str) -> Option<String> {
    let stripped = strip_conversational_wrappers(prompt);
    let raw = stripped.trim().trim_end_matches(['.', '!', '?']).trim();
    if raw.is_empty() || raw.len() > 64 {
        return None;
    }
    let lower = raw.to_ascii_lowercase();
    for sep in [" and ", " then ", ", ", "; "] {
        if lower.contains(sep) {
            return None;
        }
    }
    for prefix in ["click on ", "click ", "tap on ", "tap ", "select "] {
        if let Some(rest_low) = lower.strip_prefix(prefix) {
            let orig = raw[prefix.len()..].trim();
            let cleaned_low = rest_low.trim().trim_start_matches("the ").trim();
            let cleaned_orig = orig
                .strip_prefix("the ")
                .or_else(|| orig.strip_prefix("The "))
                .unwrap_or(orig)
                .trim()
                .trim_end_matches(" button")
                .trim_end_matches(" tab")
                .trim_end_matches(" link")
                .trim_matches('"')
                .trim();
            if cleaned_orig.is_empty() || cleaned_orig.split_whitespace().count() > 4 {
                return None;
            }
            const VISUAL_WORDS: &[&str] = &[
                "icon", "red", "blue", "green", "yellow", "black", "white", "top", "bottom",
                "left", "right", "middle", "center", "first", "second", "third", "next",
                "under", "above", "below", "corner", "picture", "image", "video",
            ];
            if VISUAL_WORDS
                .iter()
                .any(|w| cleaned_low.split_whitespace().any(|tok| tok == *w))
            {
                return None;
            }
            return Some(cleaned_orig.to_string());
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

        let yt = try_match("open youtube").unwrap();
        assert!(matches!(&yt.actions[0], Action::OpenApp { target } if target == "https://www.youtube.com"));

        // Conversational wrappers should still fire instant reflexes!
        let yt_chat = try_match("Hey Clippy, can you open youtube for me please?").unwrap();
        assert!(matches!(&yt_chat.actions[0], Action::OpenApp { target } if target == "https://www.youtube.com"));
        assert_eq!(classify_intent("Hey how are you?"), Intent::Chat);
        assert_eq!(classify_intent("What's on my screen right now?"), Intent::VisualQuestion);
        assert_eq!(classify_intent("hey clippy can you open youtube"), Intent::Action);
        assert_eq!(classify_intent("whats this agent doing"), Intent::InspectActive);
        assert_eq!(classify_intent("Hey Clippy, what is codex working on right now?"), Intent::InspectActive);
        assert_eq!(classify_intent("tldr"), Intent::InspectActive);
        assert_eq!(classify_intent("give me a tldr of this terminal"), Intent::InspectActive);

        let yts = try_match("search youtube for rust tutorials").unwrap();
        assert!(matches!(&yts.actions[0], Action::OpenApp { target } if target == "https://www.youtube.com/results?search_query=rust+tutorials"));

        let tp = try_match("type hello world").unwrap();
        assert!(matches!(&tp.actions[0], Action::Type { text } if text == "hello world"));

        let kp = try_match("press enter").unwrap();
        assert!(matches!(&kp.actions[0], Action::Keys { combo } if combo == "enter"));

        assert_eq!(try_direct_click_target("click Settings").as_deref(), Some("Settings"));
        assert_eq!(try_direct_click_target("click the first video"), None);
        assert_eq!(try_direct_click_target("click the blue icon"), None);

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

    #[test]
    fn rejects_shell_metachar_urls_and_handles_uppercase_scheme() {
        assert!(try_match("open https://example.com&calc.exe").is_none());
        assert!(try_match("go to a.com/&calc.exe").is_none());
        let p = try_match("Open HTTPS://Example.com").unwrap();
        assert!(matches!(&p.actions[0], Action::OpenApp { target } if target == "HTTPS://Example.com"));
    }
}

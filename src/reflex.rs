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

/// "Open Edge. Open Edge." is one request: speech recognition says a short phrase twice.
fn said_once(raw: &str) -> &str {
    let bare = |s: &str| s.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect::<String>();
    raw.char_indices()
        .filter(|(_, c)| matches!(c, '.' | ',' | '!' | '?'))
        .map(|(i, c)| (&raw[..i], &raw[i + c.len_utf8()..]))
        .find(|(a, b)| a.contains(' ') && bare(a) == bare(b))
        .map_or(raw, |(a, _)| a)
}

/// Strip natural spoken fillers ("hey clippy", "can you please", "for me", "right now") so
/// conversational speech hits <5 ms reflexes instead of falling through to slow vision turns.
pub fn strip_conversational_wrappers(raw: &str) -> String {
    let mut s = said_once(raw.trim()).trim_end_matches(',').to_string();
    // "Open, Edge": a pause heard as a comma
    if let Some((first, rest)) = s.split_once(", ")
        && ["open", "launch", "start", "close", "play", "click", "draw", "circle"].contains(&first.to_ascii_lowercase().as_str())
    {
        s = format!("{first} {rest}");
    }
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
        "ok",
        "okay",
        "alright",
        "all right",
        "um",
        "uh",
        "uhm",
        "umm",
        "er",
        "so",
        "well",
        "yeah",
        "yes",
        "and",
        "then",
        "quickly",
        "i want you to",
        "i need you to",
        "i'd like you to",
        "i want to",
        "i wanna",
        "i need to",
        "i'd like to",
        "i would like to",
        "can we",
        "can i",
        "try to",
        "try and",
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
    // "type thank you": there the thanks are the words asked for.
    let low = s.to_ascii_lowercase();
    if ["type ", "write "].iter().any(|v| low.starts_with(v)) {
        return s;
    }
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

/// "Stop", in the words people use for it: ends what is running and quiets the voice.
pub fn is_stop(text: &str) -> bool {
    let low = strip_conversational_wrappers(text).trim_end_matches(['.', '!', '?', ',']).trim().to_ascii_lowercase();
    matches!(
        low.as_str(),
        "stop" | "cancel" | "stop it" | "stop that" | "never mind" | "nevermind" | "forget it" | "be quiet" | "quiet" | "shut up"
            | "stop talking" | "cancel that"
    )
}

/// The time and the date, from the PC's clock.
pub fn clock_answer(prompt: &str) -> Option<String> {
    let low = strip_conversational_wrappers(prompt).trim_end_matches(['.', '!', '?']).trim().to_ascii_lowercase();
    let low = low.strip_prefix("tell me ").unwrap_or(&low);
    let time = matches!(low, "what time is it" | "what time is it now" | "what's the time" | "whats the time" | "what is the time" | "the time" | "time");
    let date = matches!(
        low,
        "what day is it" | "what day is it today" | "what day is today" | "what's the date" | "whats the date" | "what is the date"
            | "what's the date today" | "what's today's date" | "whats todays date" | "what is today's date" | "the date" | "date"
            | "what's today" | "what is today"
    );
    if !time && !date {
        return None;
    }
    let now = unsafe { windows::Win32::System::SystemInformation::GetLocalTime() };
    Some(if time { clock_time(now.wHour, now.wMinute) } else { clock_date(now.wDayOfWeek, now.wMonth, now.wDay) })
}

fn clock_time(hour: u16, minute: u16) -> String {
    format!("{}:{minute:02} {}", if hour.is_multiple_of(12) { 12 } else { hour % 12 }, if hour < 12 { "AM" } else { "PM" })
}

fn clock_date(weekday: u16, month: u16, day: u16) -> String {
    const DAYS: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
    const MONTHS: [&str; 12] = [
        "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December",
    ];
    format!("{}, {} {day}", DAYS[usize::from(weekday) % 7], MONTHS[usize::from(month.max(1) - 1) % 12])
}

/// A switch of Windows' own ("turn on bluetooth", "set a timer for 5 minutes") as the page or
/// app that has it, then the step there.
pub fn settings_task(prompt: &str) -> Option<String> {
    let clean = strip_conversational_wrappers(prompt);
    let said = clean.trim().trim_end_matches(['.', '!', '?']).trim();
    let low = said.to_ascii_lowercase();
    if ["set a timer ", "set timer ", "start a timer ", "set an alarm ", "set alarm "].iter().any(|v| low.starts_with(v)) {
        return Some(format!("open clock and {said}"));
    }
    let of = |on: &str, off: &str| -> Option<(bool, String)> {
        low.strip_prefix(on).map(|x| (true, x.to_string())).or_else(|| low.strip_prefix(off).map(|x| (false, x.to_string())))
    };
    let (on, what) = of("turn on ", "turn off ").or_else(|| of("enable ", "disable ")).or_else(|| of("switch on ", "switch off ")).or_else(|| {
        let x = low.strip_prefix("turn ")?;
        x.strip_suffix(" on").map(|x| (true, x.to_string())).or_else(|| x.strip_suffix(" off").map(|x| (false, x.to_string())))
    })?;
    let page = match what.trim_start_matches("the ").trim_start_matches("my ") {
        "bluetooth" => "bluetooth",
        "wifi" | "wi-fi" => "wifi",
        "airplane mode" => "airplane mode",
        "night light" => "night light",
        "do not disturb" => "do not disturb",
        _ => return None,
    };
    Some(format!("open {page} settings and turn {} {page}", if on { "on" } else { "off" }))
}

/// Volume, music, zoom, windows and the PC itself, in the words people use for them.
fn everyday(lower: &str) -> Option<ReflexPlan> {
    // "a bit" is a nudge, "a lot" a shove.
    let (said, much) = [(" a little bit", 0), (" a little", 0), (" a bit", 0), (" slightly", 0), (" a lot", 2)]
        .iter()
        .find_map(|(tail, much)| lower.strip_suffix(tail).map(|s| (s, *much)))
        .unwrap_or((lower, 1));
    let is = |list: &[&str]| list.contains(&said);
    let keys = |summary: &str, combo: &str, times: usize| {
        Some(ReflexPlan { summary: summary.into(), actions: vec![Action::Keys { combo: combo.into() }; times] })
    };
    let one = |summary: &str, action: Action| Some(ReflexPlan { summary: summary.into(), actions: vec![action] });
    // a press is 2 %
    let volume = [2, 5, 15][much];
    let up_down = |up: &[&str], down: &[&str], things: &[&str]| -> Option<bool> {
        let named = |verbs: &[&str]| {
            verbs.iter().any(|v| {
                things.iter().any(|t| ["", "the "].iter().any(|the| said == format!("{v} {the}{t}") || v.split_once(' ').is_some_and(|(a, b)| said == format!("{a} {the}{t} {b}"))))
            })
        };
        if named(up) { Some(true) } else { named(down).then_some(false) }
    };
    let louder = up_down(&["turn up", "raise", "increase", "bring up"], &["turn down", "lower", "decrease", "reduce", "bring down"], &["volume", "sound", "music", "audio"]);
    if louder == Some(true) || is(&["volume up", "louder", "make it louder", "turn it up", "a louder"]) {
        return keys("Volume up", "volumeup", volume);
    }
    if louder == Some(false) || is(&["volume down", "quieter", "make it quieter", "turn it down", "softer"]) {
        return keys("Volume down", "volumedown", volume);
    }
    if is(&["scroll down", "scroll up"]) && much != 1 {
        let (dy, down) = ([3, 6, 18][much], said.ends_with("down"));
        return one(if down { "Scrolled down" } else { "Scrolled up" }, Action::ScrollFront { dy: if down { -dy } else { dy }, dx: 0 });
    }
    if is(&["make the text bigger", "make it bigger", "make the font bigger", "make everything bigger", "make this bigger", "bigger text"]) {
        return keys("Zoomed in", "ctrl+plus", [1, 2, 4][much]);
    }
    if is(&["make the text smaller", "make it smaller", "make the font smaller", "make everything smaller", "make this smaller", "smaller text"]) {
        return keys("Zoomed out", "ctrl+minus", [1, 2, 4][much]);
    }
    if lower != said {
        return None;
    }
    if is(&[
        "play", "pause", "play pause", "resume media", "pause media", "unpause", "resume", "pause it", "pause this", "pause that", "pause music",
        "pause the music", "pause the song", "pause the video", "pause this video", "stop the music", "stop music", "stop the video", "play music",
        "play the music", "play the video", "resume the music", "resume the video", "resume music", "keep playing",
    ]) {
        return keys("Toggled playback", "mediaplay", 1);
    }
    if is(&["next track", "next song", "skip track", "skip song", "skip", "skip this", "skip it", "skip this song", "skip the song", "skip this one", "play the next song"]) {
        return keys("Next track", "medianext", 1);
    }
    if is(&["previous track", "prev track", "previous song", "last song", "go back a song", "play the last song", "play the previous song"]) {
        return keys("Previous track", "mediaprev", 1);
    }
    for (side, combo, summary) in [("left", "win+left", "Snapped left"), ("right", "win+right", "Snapped right")] {
        let whole = said.strip_suffix(side).map(str::trim_end).unwrap_or("");
        let verb = ["on the", "to the", "on", "to", ""].iter().find_map(|j| whole.strip_suffix(j)).unwrap_or(whole).trim_end();
        if ["put", "move", "snap"].iter().any(|v| ["this", "it", "this window", "the window"].iter().any(|w| verb == format!("{v} {w}"))) {
            return keys(summary, combo, 1);
        }
    }
    if is(&["close this window", "close the window", "close this app", "close the app"]) {
        return keys("Closed window", "alt+f4", 1);
    }
    if is(&["show my desktop", "show the desktop", "show me my desktop", "show me the desktop"]) {
        return keys("Toggled desktop", "win+d", 1);
    }
    if is(&["last tab", "go to the last tab", "switch to the last tab"]) {
        return keys("Last tab", "ctrl+9", 1);
    }
    if is(&["first tab", "go to the first tab", "switch to the first tab"]) {
        return keys("First tab", "ctrl+1", 1);
    }
    if is(&["go to the next tab", "switch to the next tab"]) {
        return keys("Next tab", "ctrl+tab", 1);
    }
    if is(&["go to the previous tab", "switch to the previous tab"]) {
        return keys("Previous tab", "ctrl+shift+tab", 1);
    }
    if is(&["make this full screen", "make this fullscreen", "make it fullscreen", "make this window full screen"]) {
        return keys("Toggled full screen", "f11", 1);
    }
    if is(&["select all and copy", "select all and copy it", "copy everything", "copy all", "copy it all", "copy all of it"]) {
        let combos = ["ctrl+a", "ctrl+c"].map(|c| Action::Keys { combo: c.into() });
        return Some(ReflexPlan { summary: "Copied all".into(), actions: combos.into() });
    }
    if ["lock", "lock up"].iter().any(|v| ["my computer", "the computer", "my pc", "the pc", "this pc", "my screen", "the screen", "windows"].iter().any(|w| said == format!("{v} {w}"))) {
        return one("Locked", Action::Lock);
    }
    if is(&["dark mode", "dark mode on", "turn on dark mode", "turn dark mode on", "switch to dark mode", "enable dark mode", "go dark", "turn off light mode"]) {
        return one("Dark mode", Action::DarkMode(true));
    }
    if is(&["light mode", "light mode on", "turn on light mode", "turn light mode on", "switch to light mode", "enable light mode", "turn off dark mode", "turn dark mode off", "disable dark mode"]) {
        return one("Light mode", Action::DarkMode(false));
    }
    if up_down(&["turn up", "raise", "increase"], &["turn down", "lower", "decrease", "reduce"], &["brightness", "screen brightness"]).is_some() {
        return one("Opened Display settings", Action::OpenApp { target: "ms-settings:display".into() });
    }
    None
}

/// A question about today's world, which no model on this PC knows the answer to.
fn is_live_question(lower: &str) -> bool {
    const LIVE: &[&str] = &["weather", "forecast", "temperature outside", "score", "stock price", "price of ", "news", "exchange rate", "going to rain", "going to snow", "open today"];
    const HERE: &[&str] = &["this", "that", "here", "screen", "page", "window"];
    ["what", "how", "is it", "when", "who", "tell me", "will it"].iter().any(|q| lower.starts_with(q))
        && LIVE.iter().any(|w| lower.contains(w))
        && !lower.split(|c: char| !c.is_alphanumeric()).any(|w| HERE.contains(&w))
}

/// "watch netflix", "play some lofi", "listen to jazz": the place, or a search on YouTube.
fn media_request(prompt: &str) -> Option<Result<String, String>> {
    let clean = strip_conversational_wrappers(prompt);
    let said = clean.trim().trim_end_matches(['.', '!', '?']).trim();
    let low = said.to_ascii_lowercase();
    if low.len() != said.len() || several_steps(&low) {
        return None;
    }
    let verb = ["watch ", "play ", "listen to ", "put on "].iter().find(|v| low.starts_with(**v))?;
    let what = &low[verb.len()..];
    if known_site_url(what).is_some() {
        return Some(Ok(what.to_string()));
    }
    let some = what.strip_prefix("some ");
    let words: Vec<&str> = what.split_whitespace().collect();
    let on_screen = words.iter().any(|w| ON_SCREEN_WORDS.contains(w)) || ["the", "my", "for", "me", "a"].contains(&words.first().copied().unwrap_or("the"));
    if on_screen || words.len() > 8 || (*verb == "put on " && some.is_none()) || what.contains(" on ") {
        return None;
    }
    Some(Err(said[said.len() - some.unwrap_or(what).len()..].to_string()))
}

/// Classify whether a spoken/typed message is pure conversational chat (~300 ms text-only),
/// a visual question about the screen (1-shot frame answer, no clicking), or a desktop action.
pub fn classify_intent(prompt: &str) -> Intent {
    // An "open ..." that resolves (or has a definite answer such as "not installed") is an
    // action however it is phrased: "can you pull up spotify?" is not small talk.
    if !matches!(plan(prompt), Ok(None))
        || !matches!(extract_launch_prefix(prompt), Ok(None))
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
        "draw ", "circle ", "underline ", "check ", "uncheck ", "tick ", "untick ", "fill ", "pick ", "choose ", "set ", "turn ",
        "switch", "change ", "go back", "go forward", "go ", "send ", "reply ", "delete ", "remove ", "rename ", "add ", "put ", "create ",
        "make the ", "make a new ", "expand ", "collapse ", "attach ", "upload ", "submit", "sign in", "sign out", "log in", "log out",
        "zoom ", "resize ", "show ", "hide ", "find ", "look up ", "buy ", "book ", "cancel", "accept", "decline", "refresh", "reload", "cut",
        "print", "exit", "quit ", "stop ", "resume", "skip", "answer ", "run ", "bring ", "pull ", "use ", "swipe ", "hover ", "double-click ",
        "right-click ",
    ];
    if ACTION_VERBS.iter().any(|v| low.starts_with(v) || low == v.trim()) {
        return Intent::Action;
    }

    // Conversational greetings, thanks, and general questions (text-only ~300 ms!).
    const CHAT_EXACT: &[&str] = &[
        "hi", "hello", "hey", "yo", "sup", "thanks", "thank you", "cool", "nice", "awesome", "help",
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
    // A sentence that asks for nothing to be done is talked to. It used to go to the model as a
    // task, and a model told to act on "and then he said" clicks something.
    Intent::Chat
}

/// The thing a one-step command points at: "click on the red penguin" -> "the red penguin".
/// `None`: the command is not a verb and a thing ("turn on bluetooth"), or it has more steps.
pub fn aimed_at(prompt: &str) -> Option<String> {
    let stripped = strip_conversational_wrappers(prompt);
    let raw = stripped.trim().trim_end_matches(['.', '!', '?']).trim();
    let low = raw.to_ascii_lowercase();
    if low.len() != raw.len() || several_steps(&low) {
        return None;
    }
    const VERBS: &[&str] = &[
        "double click on ", "double click ", "double-click ", "right click on ", "right click ", "right-click ", "click on ", "click ",
        "tap on ", "tap ", "press on ", "press ", "hit ", "select ", "choose ", "pick ", "open up ", "opened ", "open ", "launch ",
        "start ", "run ", "pull up ", "bring up ", "show me ", "go to ", "switch to ", "focus ", "close ",
    ];
    let v = VERBS.iter().find(|v| low.starts_with(**v))?;
    let what = raw[v.len()..].trim().trim_matches('"');
    (!what.is_empty()).then(|| what.to_string())
}

/// A task of more than one step ("open mail and find the invoice").
pub fn several_steps(low: &str) -> bool {
    [" and ", " then ", ", ", "; "].iter().any(|w| low.contains(w))
}

/// Resolve friendly app names ("Settings", "VS Code", "Chrome") to exact Windows launch targets.
pub fn resolve_app_alias(raw: &str) -> String {
    if let Some((_, target)) = known_app_target(raw) {
        return target.to_string();
    }
    raw.to_string()
}

/// Parts of Windows itself: always present, so they open without looking anything up.
/// Everything else (Chrome, Spotify, KiCad...) is found in the Start menu by [`crate::apps`].
fn known_app_target(name: &str) -> Option<(&'static str, &'static str)> {
    match name.trim().to_ascii_lowercase().as_str() {
        "notepad" => Some(("Notepad", "notepad.exe")),
        "calculator" | "calc" => Some(("Calculator", "calc.exe")),
        "settings" | "windows settings" => Some(("Settings", "ms-settings:")),
        "explorer" | "file explorer" | "files" | "windows explorer" | "file manager" => {
            Some(("File Explorer", "explorer.exe"))
        }
        "terminal" | "windows terminal" | "wt" => Some(("Terminal", "wt.exe")),
        "task manager" | "taskmgr" => Some(("Task Manager", "taskmgr.exe")),
        "paint" | "mspaint" => Some(("Paint", "mspaint.exe")),
        "snipping tool" | "screenshot" => Some(("Snipping Tool", "ms-screenclip:")),
        "store" | "microsoft store" | "app store" => Some(("Microsoft Store", "ms-windows-store:")),
        "clock" | "timer" | "alarm" | "alarms" => Some(("Clock", "ms-clock:")),
        "photos" => Some(("Photos", "ms-photos:")),
        _ => None,
    }
}

/// The user's own folders. `explicit` = they said "folder" or "my", which settles words that
/// are also apps ("music").
fn known_folder(name: &str, explicit: bool) -> Option<(&'static str, &'static str)> {
    match name {
        "downloads" | "download" => Some(("Downloads", "shell:Downloads")),
        "desktop" => Some(("Desktop", "shell:Desktop")),
        "documents" | "docs" if explicit || name == "documents" => {
            Some(("Documents", "shell:Personal"))
        }
        "pictures" => Some(("Pictures", "shell:My Pictures")),
        "videos" => Some(("Videos", "shell:My Video")),
        "music" if explicit => Some(("Music", "shell:My Music")),
        "home" | "user" | "profile" if explicit => Some(("Home", "shell:Profile")),
        "recycle bin" | "trash" => Some(("Recycle Bin", "shell:RecycleBinFolder")),
        "this pc" | "computer" => Some(("This PC", "shell:MyComputerFolder")),
        _ => None,
    }
}

/// Pages of the Settings app people ask for by name ("open bluetooth settings").
fn settings_page(name: &str) -> Option<(&'static str, &'static str)> {
    let key = name
        .strip_suffix(" settings")
        .or_else(|| name.strip_prefix("settings for "))?
        .trim();
    match key {
        "bluetooth" | "bluetooth and devices" | "devices" => Some(("Bluetooth", "ms-settings:bluetooth")),
        "display" | "screen" | "monitor" | "brightness" => Some(("Display", "ms-settings:display")),
        "wifi" | "wi-fi" | "wireless" => Some(("Wi-Fi", "ms-settings:network-wifi")),
        "airplane mode" | "airplane" | "flight mode" => Some(("Airplane mode", "ms-settings:network-airplanemode")),
        "network" | "internet" | "network and internet" => Some(("Network", "ms-settings:network")),
        "vpn" => Some(("VPN", "ms-settings:network-vpn")),
        "sound" | "audio" | "volume" => Some(("Sound", "ms-settings:sound")),
        "notification" | "notifications" => Some(("Notifications", "ms-settings:notifications")),
        "power" | "battery" | "power and battery" => Some(("Power", "ms-settings:powersleep")),
        "storage" | "disk" => Some(("Storage", "ms-settings:storagesense")),
        "apps" | "app" | "installed apps" => Some(("Installed apps", "ms-settings:appsfeatures")),
        "default apps" => Some(("Default apps", "ms-settings:defaultapps")),
        "startup" | "startup apps" => Some(("Startup apps", "ms-settings:startupapps")),
        "update" | "updates" | "windows update" => Some(("Windows Update", "ms-settings:windowsupdate")),
        "personalization" | "personalisation" | "theme" | "themes" => {
            Some(("Personalization", "ms-settings:personalization"))
        }
        "background" | "wallpaper" => Some(("Background", "ms-settings:personalization-background")),
        "color" | "colors" | "colour" | "dark mode" => Some(("Colors", "ms-settings:colors")),
        "lock screen" => Some(("Lock screen", "ms-settings:lockscreen")),
        "taskbar" => Some(("Taskbar", "ms-settings:taskbar")),
        "date" | "time" | "date and time" | "clock" => Some(("Date & time", "ms-settings:dateandtime")),
        "language" | "region" | "language and region" => Some(("Language", "ms-settings:regionlanguage")),
        "mouse" => Some(("Mouse", "ms-settings:mousetouchpad")),
        "touchpad" => Some(("Touchpad", "ms-settings:devices-touchpad")),
        "keyboard" | "typing" => Some(("Typing", "ms-settings:typing")),
        "printer" | "printers" => Some(("Printers", "ms-settings:printers")),
        "account" | "accounts" => Some(("Accounts", "ms-settings:yourinfo")),
        "sign-in" | "sign in" | "password" => Some(("Sign-in options", "ms-settings:signinoptions")),
        "privacy" | "security" | "privacy and security" => Some(("Privacy", "ms-settings:privacy")),
        "camera" => Some(("Camera privacy", "ms-settings:privacy-webcam")),
        "microphone" | "mic" => Some(("Microphone privacy", "ms-settings:privacy-microphone")),
        "night light" => Some(("Night light", "ms-settings:nightlight")),
        "focus" | "do not disturb" => Some(("Focus", "ms-settings:quiethours")),
        "accessibility" => Some(("Accessibility", "ms-settings:easeofaccess")),
        "gaming" | "game mode" => Some(("Gaming", "ms-settings:gaming-gamemode")),
        "about" | "system" | "pc" => Some(("About", "ms-settings:about")),
        _ => None,
    }
}

/// Names people use for apps that the Start menu lists under a longer one, and well-known
/// apps worth a straight "not installed" instead of a slow hunt across the screen.
/// Returns (Start menu name to look for, name to show).
fn well_known_app(name: &str) -> Option<(&'static str, &'static str)> {
    Some(match name {
        "chrome" | "google chrome" => ("Google Chrome", "Chrome"),
        "edge" | "microsoft edge" => ("Microsoft Edge", "Edge"),
        "firefox" | "mozilla firefox" => ("Firefox", "Firefox"),
        "brave" | "brave browser" => ("Brave", "Brave"),
        "opera" => ("Opera", "Opera"),
        "code" | "vscode" | "vs code" | "visual studio code" => ("Visual Studio Code", "VS Code"),
        "visual studio" => ("Visual Studio", "Visual Studio"),
        // Through the Start menu like any app: "powershell.exe" as a bare target asked the
        // owner to confirm a launch they had just typed.
        "powershell" => ("PowerShell", "PowerShell"),
        "windows powershell" => ("Windows PowerShell", "Windows PowerShell"),
        "cmd" | "command prompt" | "command line" => ("Command Prompt", "Command Prompt"),
        "cursor" => ("Cursor", "Cursor"),
        "word" | "microsoft word" => ("Word", "Word"),
        "excel" | "microsoft excel" => ("Excel", "Excel"),
        "powerpoint" | "microsoft powerpoint" => ("PowerPoint", "PowerPoint"),
        "onenote" | "one note" => ("OneNote", "OneNote"),
        "teams" | "microsoft teams" => ("Microsoft Teams", "Teams"),
        "wordpad" => ("WordPad", "WordPad"),
        "steam" => ("Steam", "Steam"),
        "obsidian" => ("Obsidian", "Obsidian"),
        "vlc" | "vlc player" | "vlc media player" => ("VLC media player", "VLC"),
        "obs" | "obs studio" => ("OBS Studio", "OBS"),
        "photoshop" | "adobe photoshop" => ("Photoshop", "Photoshop"),
        "blender" => ("Blender", "Blender"),
        "gimp" => ("GIMP", "GIMP"),
        "audacity" => ("Audacity", "Audacity"),
        "itunes" => ("iTunes", "iTunes"),
        "signal" => ("Signal", "Signal"),
        "zoom" => ("Zoom", "Zoom"),
        "minecraft" => ("Minecraft", "Minecraft"),
        _ => return None,
    })
}

/// Sites that are usually also a desktop app: the installed app wins over the web page.
const APP_BEFORE_SITE: &[&str] = &[
    "claude", "chatgpt", "slack", "notion", "figma", "linear", "whatsapp", "outlook", "discord",
    "spotify", "telegram", "perplexity",
];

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
        "discord" => Some(("Discord", "https://discord.com/app")),
        "spotify" => Some(("Spotify", "https://open.spotify.com")),
        "telegram" => Some(("Telegram", "https://web.telegram.org")),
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
    // A page of the Settings app: "ms-settings:" plus a plain page name.
    if let Some(page) = t.strip_prefix("ms-settings:")
        && page.len() <= 48
        && page.bytes().all(|b| b.is_ascii_lowercase() || b == b'-')
    {
        return true;
    }
    matches!(
        t.as_str(),
        "notepad.exe"
            | "calc.exe"
            | "ms-settings:"
            | "explorer.exe"
            | "shell:downloads"
            | "shell:desktop"
            | "shell:personal"
            | "shell:my pictures"
            | "shell:my video"
            | "shell:my music"
            | "shell:profile"
            | "shell:recyclebinfolder"
            | "shell:mycomputerfolder"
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

/// Words that start a second command after "and" or a comma: "type hi and click send" is two
/// steps, "type salt and pepper" is one text.
const CHAIN_VERBS: &[&str] = &[
    "click", "double", "right", "press", "hit", "tap", "open", "close", "save", "send", "submit",
    "select", "choose", "pick", "scroll", "go", "search", "switch", "focus", "copy", "paste",
    "cut", "undo", "redo", "delete", "clear", "check", "uncheck", "enable", "disable", "turn",
    "minimize", "maximize", "refresh", "reload", "launch", "start", "run", "play", "pause",
    "wait", "type", "write", "enter", "then", "fill", "set", "show", "take", "find",
];

/// "type salt and pepper", "type hello, world and press enter": everything after "type" is the
/// text, its "and"s and commas included (these used to go to the model: 10-30 s, and it typed
/// the words several times). Not when a second command follows ("type hi and click send",
/// "type x then save"): those are steps for the window commands and the model.
fn type_reflex(raw: &str) -> Option<ReflexPlan> {
    let lower = raw.to_ascii_lowercase();
    if !lower.starts_with("type ") || raw.len() > 2_000 {
        return None;
    }
    let mut body = raw[5..].trim();
    let mut enter = false;
    for tail in [
        " and then press enter",
        " and press enter",
        " then press enter",
        " and hit enter",
        " then hit enter",
        ", press enter",
        ", then press enter",
    ] {
        if body.len() > tail.len() && body.to_ascii_lowercase().ends_with(tail) {
            body = body[..body.len() - tail.len()].trim_end();
            enter = true;
            break;
        }
    }
    let quoted = body.len() >= 2 && body.starts_with('"') && body.ends_with('"') && body[1..body.len() - 1].find('"').is_none();
    if !quoted {
        let low = body.to_ascii_lowercase();
        if low.contains(" then ") {
            return None;
        }
        for sep in [" and ", ", ", "; "] {
            let mut from = 0;
            while let Some(i) = low[from..].find(sep) {
                let after = &low[from + i + sep.len()..];
                let word = after.split_whitespace().next().unwrap_or("");
                if CHAIN_VERBS.contains(&word) {
                    return None;
                }
                from += i + sep.len();
            }
        }
    }
    let text = if quoted { &body[1..body.len() - 1] } else { body.trim_matches('"') };
    if text.trim().is_empty() {
        return None;
    }
    let text = text.to_string();
    let mut actions = vec![Action::Type { text: text.clone() }];
    let summary = if enter {
        actions.push(Action::Keys { combo: "enter".into() });
        format!("Typed {text:?} and pressed enter")
    } else {
        format!("Typed {text:?}")
    };
    Some(ReflexPlan { summary, actions })
}

/// Try to resolve a simple single-step user prompt into instant local actions (zero LLM call).
/// Returns `None` for any multi-step, conditional, or ambiguous task so the vision model handles it.
pub fn try_match(prompt: &str) -> Option<ReflexPlan> {
    let stripped = strip_conversational_wrappers(prompt);
    let raw = stripped.trim();
    if let Some(p) = type_reflex(raw) {
        return Some(p);
    }
    if raw.is_empty() || raw.len() > 120 {
        return None;
    }
    let lower = raw
        .trim_end_matches(['.', '!', '?'])
        .trim()
        .to_ascii_lowercase();

    if let Some(p) = everyday(&lower) {
        return Some(p);
    }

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
        "copy" | "copy that" | "copy this" | "copy it" => Some(("Copied", "ctrl+c")),
        "paste" | "paste it" | "paste that" | "paste here" | "paste it here" => Some(("Pasted", "ctrl+v")),
        "cut" | "cut that" | "cut this" | "cut it" => Some(("Cut", "ctrl+x")),
        "undo" | "undo that" | "undo it" | "undo this" => Some(("Undid", "ctrl+z")),
        "redo" | "redo that" | "redo it" => Some(("Redid", "ctrl+y")),
        "select all" | "select everything" | "select all text" => Some(("Selected all", "ctrl+a")),
        "save" | "save file" | "save it" | "save this" | "save the file" => Some(("Saved", "ctrl+s")),
        "save as" | "save this as" | "save it as" => Some(("Opened Save as", "ctrl+shift+s")),
        "screenshot" | "take a screenshot" | "take screenshot" | "snip" | "screen snip"
        | "grab the screen" => Some(("Snipping", "win+shift+s")),
        "find" | "open find" => Some(("Opened find", "ctrl+f")),
        "zoom in" => Some(("Zoomed in", "ctrl+plus")),
        "zoom out" => Some(("Zoomed out", "ctrl+minus")),
        "reset zoom" => Some(("Reset zoom", "ctrl+0")),
        "next tab" => Some(("Next tab", "ctrl+tab")),
        "previous tab" | "prev tab" => Some(("Previous tab", "ctrl+shift+tab")),
        "switch window" | "alt tab" | "next window" => Some(("Switched window", "alt+tab")),
        "snap left" | "window left" => Some(("Snapped left", "win+left")),
        "snap right" | "window right" => Some(("Snapped right", "win+right")),
        "minimize" | "minimize window" | "minimize this" | "minimize this window" | "hide this window" => {
            Some(("Minimized window", "win+down"))
        }
        "minimize all" | "minimize everything" | "minimize all windows" | "hide all windows" => {
            Some(("Minimized all windows", "win+m"))
        }
        "full screen" | "fullscreen" | "go full screen" | "toggle full screen" | "exit full screen"
        | "make it full screen" => Some(("Toggled full screen", "f11")),
        "new window" | "open a new window" | "open new window" => Some(("Opened new window", "ctrl+n")),
        "new incognito window" | "new private window" | "open an incognito window"
        | "open a private window" => Some(("Opened private window", "ctrl+shift+n")),
        "print" | "print this" | "print this page" => Some(("Opened print", "ctrl+p")),
        "rename" | "rename this" | "rename it" => Some(("Renaming", "f2")),
        "emoji" | "emojis" | "open emoji" | "open emojis" | "open the emoji picker" | "open emoji picker"
        | "emoji picker" => Some(("Opened emoji", "win+.")),
        "open run" | "open the run dialog" | "run dialog" | "open run dialog" => Some(("Opened Run", "win+r")),
        "find on page" | "search this page" | "search the page" => Some(("Opened find", "ctrl+f")),
        "bookmark this" | "bookmark this page" | "bookmark page" => Some(("Bookmarked", "ctrl+d")),
        "focus the address bar" | "address bar" | "go to the address bar" => Some(("Address bar", "ctrl+l")),
        "maximize" | "maximize window" => Some(("Maximized window", "win+up")),
        "show desktop" => Some(("Toggled desktop", "win+d")),
        "start menu" | "open start" | "open start menu" | "open the start menu" => {
            Some(("Opened Start", "win"))
        }
        "open search" | "open windows search" => Some(("Opened search", "win+s")),
        "task view" | "open task view" => Some(("Opened Task View", "win+tab")),
        "open notifications" | "open notification center" | "open the notification center" => {
            Some(("Opened notifications", "win+n"))
        }
        "open quick settings" | "quick settings" => Some(("Opened quick settings", "win+a")),
        "open clipboard history" | "clipboard history" => Some(("Opened clipboard history", "win+v")),
        "open file" | "open a file" => Some(("Opened file picker", "ctrl+o")),
        "close window" | "close app" => Some(("Closed window", "alt+f4")),
        "mute" | "unmute" | "toggle mute" | "mute the sound" | "mute sound" | "mute audio" | "mute it"
        | "mute the volume" | "unmute the sound" | "mute my computer" | "mute the computer" => Some(("Toggled mute", "volumemute")),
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
                actions: vec![Action::ScrollFront { dy: -6, dx: 0 }],
            });
        }
        "scroll up" | "page up" => {
            return Some(ReflexPlan {
                summary: "Scrolled up".into(),
                actions: vec![Action::ScrollFront { dy: 6, dx: 0 }],
            });
        }
        "scroll left" => {
            return Some(ReflexPlan {
                summary: "Scrolled left".into(),
                actions: vec![Action::ScrollFront { dy: 0, dx: -6 }],
            });
        }
        "scroll right" => {
            return Some(ReflexPlan {
                summary: "Scrolled right".into(),
                actions: vec![Action::ScrollFront { dy: 0, dx: 6 }],
            });
        }
        "scroll to top" | "go to top" | "go to the top" | "scroll to the top" => {
            return Some(ReflexPlan {
                summary: "Scrolled to top".into(),
                actions: vec![Action::Keys {
                    combo: "ctrl+home".into(),
                }],
            });
        }
        "scroll to bottom" | "go to bottom" | "go to the bottom" | "scroll to the bottom" => {
            return Some(ReflexPlan {
                summary: "Scrolled to bottom".into(),
                actions: vec![Action::Keys {
                    combo: "ctrl+end".into(),
                }],
            });
        }
        _ => {}
    }

    // 3. Open a part of Windows, a folder, a Settings page, a popular site or a URL.
    //    (Installed apps need the Start menu list: see `plan`.)
    if let Some(req) = open_request(raw)
        && let Some(t) = static_target(&req)
    {
        return Some(ReflexPlan {
            summary: format!("Opened {}", t.label),
            actions: vec![t.action],
        });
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
        ("search the web for ", "Google", "https://www.google.com/search?q="),
        ("search google for ", "Google", "https://www.google.com/search?q="),
        ("look up ", "Google", "https://www.google.com/search?q="),
    ];
    if is_live_question(&lower) {
        return Some(ReflexPlan {
            summary: format!("Searched Google for {lower:?}"),
            actions: vec![Action::OpenApp { target: format!("https://www.google.com/search?q={}", encode_query(&lower)) }],
        });
    }
    // "look up the invoice in my mail" is a job for the window, not the web.
    let in_an_app = lower.starts_with("look up ") && [" in ", " on ", " here"].iter().any(|w| lower.contains(w));
    for (prefix, site, base) in SITE_SEARCHES {
        if let Some(rest) = lower.strip_prefix(prefix).filter(|_| !in_an_app) {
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

    // 5. Key-combo reflexes (~10 ms, zero model tokens). Typing is `type_reflex`, above.
    for prefix in ["press ", "hit "] {
        if let Some(rest) = lower.strip_prefix(prefix)
            && let Some(combo) = crate::actions::spoken_combo(rest)
        {
            return Some(ReflexPlan {
                summary: format!("Pressed {combo}"),
                actions: vec![Action::Keys { combo }],
            });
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

/// What the user asked to open, with the filler words taken off.
#[derive(Clone, Debug, PartialEq)]
pub struct OpenRequest {
    /// Lowercase name: "open up the Calculator app" -> "calculator".
    pub name: String,
    /// The words after the verb exactly as typed (a URL path keeps its case).
    pub typed: String,
    /// "open", "launch", "run"... name an app. "go to", "show me" usually name a place.
    pub strong: bool,
    /// The user said "folder" or "my".
    pub folder_hint: bool,
}

/// One resolved thing to open.
#[derive(Clone, Debug, PartialEq)]
pub struct OpenTarget {
    pub label: String,
    pub action: Action,
    pub web: bool,
}

const OPEN_VERBS: &[(&str, bool)] = &[
    ("open up ", true),
    ("open ", true),
    ("let's open ", true),
    ("lets open ", true),
    // how "open" comes back from a microphone
    ("opened ", true),
    ("opening ", true),
    ("opens ", true),
    ("launch ", true),
    ("start up ", true),
    ("start ", true),
    ("run ", true),
    ("pull up ", true),
    ("bring up ", true),
    ("fire up ", true),
    ("boot up ", true),
    ("load up ", true),
    ("show me ", false),
    ("take me to ", false),
    ("navigate to ", false),
    ("go to ", false),
    ("visit ", false),
];

/// Parse a single-step "open X" in any of the ways people say it:
/// "open up the calculator", "launch my downloads folder", "pull up a new notepad window".
pub fn open_request(prompt: &str) -> Option<OpenRequest> {
    let stripped = strip_conversational_wrappers(prompt);
    let raw = stripped.trim().trim_end_matches(['.', '!', '?']).trim();
    if raw.is_empty() || raw.len() > 120 {
        return None;
    }
    let lower = raw.to_ascii_lowercase();
    for sep in [" and ", " then ", ", ", "; "] {
        if lower.contains(sep) {
            return None;
        }
    }
    let (verb, strong) = OPEN_VERBS.iter().find(|(v, _)| lower.starts_with(v))?;
    let typed = raw[verb.len()..].trim().to_string();
    let mut name = lower[verb.len()..].trim();
    let mut folder_hint = false;

    loop {
        let before = name;
        for lead in ["the ", "my ", "a ", "an ", "new ", "another ", "me ", "up "] {
            if let Some(rest) = name.strip_prefix(lead) {
                folder_hint |= lead == "my ";
                name = rest.trim_start();
            }
        }
        for tail in [" app", " application", " program", " window", " again", " now"] {
            if let Some(rest) = name.strip_suffix(tail) {
                name = rest.trim_end();
            }
        }
        for tail in [" folder", " directory"] {
            if let Some(rest) = name.strip_suffix(tail) {
                folder_hint = true;
                name = rest.trim_end();
            }
        }
        if name == before {
            break;
        }
    }
    let name = match name {
        "browser" | "web browser" | "internet browser" | "default browser" | "internet" => "browser",
        other => other.strip_suffix(" browser").map(str::trim_end).unwrap_or(other),
    };
    if name.is_empty() || name.split_whitespace().count() > 5 {
        return None;
    }
    Some(OpenRequest {
        name: name.to_string(),
        typed,
        strong: *strong,
        folder_hint,
    })
}

/// Targets that need no lookup: parts of Windows, folders, Settings pages, sites, URLs.
fn static_target(req: &OpenRequest) -> Option<OpenTarget> {
    let name = req.name.as_str();
    if let Some((label, target)) = known_app_target(name) {
        return Some(OpenTarget {
            label: label.into(),
            action: Action::OpenApp { target: target.into() },
            web: false,
        });
    }
    if let Some((label, target)) = known_folder(name, req.folder_hint) {
        return Some(OpenTarget {
            label: label.into(),
            action: Action::OpenApp { target: target.into() },
            web: false,
        });
    }
    if let Some((label, target)) = settings_page(name) {
        return Some(OpenTarget {
            label: format!("{label} settings"),
            action: Action::OpenApp { target: target.into() },
            web: false,
        });
    }
    if let Some((label, url)) = known_site_url(name) {
        return Some(OpenTarget {
            label: label.into(),
            action: Action::OpenApp { target: url.into() },
            web: true,
        });
    }
    if looks_like_domain(name) {
        // Keep the case the user typed (URL paths are case-sensitive).
        let typed = if req.typed.to_ascii_lowercase() == name { req.typed.as_str() } else { name };
        let low = typed.to_ascii_lowercase();
        let url = if low.starts_with("http://") || low.starts_with("https://") {
            typed.to_string()
        } else {
            format!("https://{typed}")
        };
        return Some(OpenTarget {
            label: url.clone(),
            action: Action::OpenApp { target: url },
            web: true,
        });
    }
    None
}

fn app_target(app: crate::apps::InstalledApp) -> OpenTarget {
    OpenTarget {
        label: app.name.clone(),
        action: Action::LaunchApp { name: app.name, id: app.id },
        web: false,
    }
}

/// An installed desktop app that should win over the same-named web page ("open claude").
fn app_before_site(req: &OpenRequest) -> Option<OpenTarget> {
    use crate::apps::{Lookup, STRONG_MATCH, find};
    if !req.strong || !APP_BEFORE_SITE.contains(&req.name.as_str()) {
        return None;
    }
    match find(&req.name, STRONG_MATCH) {
        Lookup::Found(app) => Some(app_target(app)),
        _ => None,
    }
}

/// Words that point at something on screen, not at an app: leave those to UIA and vision.
const ON_SCREEN_WORDS: &[&str] = &[
    "this", "that", "it", "these", "those", "here", "there", "link", "button", "menu", "tab",
    "icon", "file", "page", "first", "second", "third", "last", "next", "previous", "selected",
    "one", "top", "bottom", "result", "results", "item", "attachment", "image", "video",
    // "start over", "run on", "open up": words of a sentence, not of an app name.
    "over", "again", "now", "up", "down", "on", "off", "out", "back", "all", "everything",
];

/// The app, place or site a name that matched nothing nearly is: "egde", "hedge" for Edge. The
/// apps of this PC count beside the names everybody uses.
fn nearly(req: &OpenRequest) -> Option<OpenRequest> {
    let on_screen = req.name.split_whitespace().any(|t| ON_SCREEN_WORDS.contains(&t));
    if on_screen || !req.strong {
        // "this cord", "file explore", "go to utube": only a name everybody uses, and no short one
        let name = crate::hear::closest(&req.name, crate::hear::NAMES.iter().copied()).filter(|_| req.name.len() >= 5)?;
        return Some(OpenRequest { name: name.into(), strong: true, ..req.clone() });
    }
    let apps = crate::apps::installed_apps();
    let own = apps.iter().map(|a| a.name.as_str());
    let name = crate::hear::closest(&req.name, crate::hear::NAMES.iter().copied())
        .map(str::to_string)
        .or_else(|| crate::hear::closest(&req.name, own).map(str::to_lowercase))?;
    (name != req.name).then(|| OpenRequest { name, strong: true, ..req.clone() })
}

/// Look the name up in this PC's Start menu, then what it nearly is. `Err` is a definite answer for the user
/// ("Chrome is not installed"); `Ok(None)` means it is not an app request we can settle.
fn installed_target(req: &OpenRequest) -> Result<Option<OpenTarget>, String> {
    let as_said = listed_target(req);
    if !matches!(as_said, Ok(None)) {
        return as_said;
    }
    match nearly(req) {
        Some(near) => match app_before_site(&near).or_else(|| static_target(&near)) {
            Some(t) => Ok(Some(t)),
            None => listed_target(&near),
        },
        None => Ok(None),
    }
}

fn listed_target(req: &OpenRequest) -> Result<Option<OpenTarget>, String> {
    use crate::apps::{Lookup, STRONG_MATCH, WEAK_MATCH, default_browser_name, find, find_or_recheck};
    let name = req.name.as_str();

    if name == "browser" {
        if let Some(browser) = default_browser_name()
            && let Lookup::Found(app) = find(&browser, 76)
        {
            return Ok(Some(app_target(app)));
        }
        return Ok(Some(OpenTarget {
            label: "browser".into(),
            action: Action::OpenApp { target: "https://www.google.com".into() },
            web: true,
        }));
    }

    if let Some((start_name, label)) = well_known_app(name) {
        if !req.strong {
            return Ok(None);
        }
        return match find_or_recheck(start_name, 76) {
            Lookup::Found(app) => Ok(Some(app_target(app))),
            // Two editions of the app the user named (stable + beta): take the first.
            Lookup::Ambiguous(names) => Ok(names
                .first()
                .and_then(|n| find(n, STRONG_MATCH).found())
                .map(app_target)),
            Lookup::None => Err(format!("{label} is not installed")),
        };
    }

    // The exact name of an installed app always counts ("go to spotify", "open one note").
    if let Lookup::Found(app) = find(name, STRONG_MATCH) {
        return Ok(Some(app_target(app)));
    }
    if !req.strong || name.split_whitespace().any(|t| ON_SCREEN_WORDS.contains(&t)) {
        return Ok(None);
    }
    match find_or_recheck(name, WEAK_MATCH) {
        Lookup::Found(app) => Ok(Some(app_target(app))),
        Lookup::Ambiguous(names) => Err(format!("\"{name}\" matches several apps: {}", names.join(", "))),
        Lookup::None => Ok(None),
    }
}

/// Everything a single-step prompt can be settled to without a model: hotkeys, scrolls,
/// typing, searches and "open ..." of anything on this PC. `Err` is a definite answer to
/// show the user instead of acting ("Chrome is not installed").
pub fn plan(prompt: &str) -> Result<Option<ReflexPlan>, String> {
    let req = open_request(prompt);
    let opened = |t: OpenTarget| ReflexPlan {
        summary: format!("Opened {}", t.label),
        actions: vec![t.action],
    };
    if let Some(t) = req.as_ref().and_then(app_before_site) {
        return Ok(Some(opened(t)));
    }
    if let Some(p) = try_match(prompt) {
        return Ok(Some(p));
    }
    match media_request(prompt) {
        Some(Ok(place)) => return plan(&format!("open {place}")),
        Some(Err(what)) => return plan(&format!("search youtube for {what}")),
        None => {}
    }
    if let Some(p) = close_plan(prompt)? {
        return Ok(Some(p));
    }
    if let Some(req) = req {
        return Ok(installed_target(&req)?.map(opened));
    }
    if let Some(p) = open_several(prompt)? {
        return Ok(Some(p));
    }
    let stripped = strip_conversational_wrappers(prompt);
    // A name alone ("Edge."), its verb lost on the way: nothing else is meant by it.
    let bare = stripped.trim().trim_end_matches(['.', '!', '?']).trim().to_ascii_lowercase();
    if bare.len() >= 4 && crate::hear::NAMES.contains(&bare.as_str()) && bare != "browser" {
        return plan(&format!("open {bare}"));
    }
    plan_chain(stripped.trim())
}

/// "open Edge, Spotify and Notepad": each of them, when every one is something to open.
fn open_several(prompt: &str) -> Result<Option<ReflexPlan>, String> {
    let stripped = strip_conversational_wrappers(prompt);
    let raw = stripped.trim().trim_end_matches(['.', '!', '?']);
    let low = raw.to_ascii_lowercase();
    let Some((verb, _)) = OPEN_VERBS.iter().find(|(v, strong)| *strong && low.starts_with(v)) else { return Ok(None) };
    let list = low[verb.len()..].replace(", and ", ", ").replace(" and ", ", ");
    let names: Vec<&str> = list.split(", ").map(str::trim).filter(|n| !n.is_empty()).collect();
    if !(2..=6).contains(&names.len()) {
        return Ok(None);
    }
    let (mut actions, mut labels) = (Vec::new(), Vec::new());
    for name in names {
        let Some(req) = open_request(&format!("open {name}")) else { return Ok(None) };
        let found = match app_before_site(&req).or_else(|| static_target(&req)) {
            Some(t) => Some(t),
            // "open notepad and discuss it": the second is no name, so this is no list.
            None => listed_target(&req)?,
        };
        let Some(t) = found else { return Ok(None) };
        labels.push(t.label);
        actions.push(t.action);
    }
    Ok(Some(ReflexPlan { summary: format!("Opened {}", labels.join(", ")), actions }))
}

/// "close notepad", "quit spotify", "close all chrome windows": the app's name and whether
/// every window of it is meant.
fn close_request(prompt: &str) -> Option<(String, bool)> {
    let stripped = strip_conversational_wrappers(prompt);
    let low = stripped.trim().trim_end_matches(['.', '!', '?']).trim().to_ascii_lowercase();
    if [" and ", " then ", ", ", "; "].iter().any(|sep| low.contains(sep)) {
        return None;
    }
    let mut name = ["close ", "quit ", "exit "].iter().find_map(|v| low.strip_prefix(v))?.trim();
    let mut all = false;
    loop {
        let before = name;
        for lead in ["the ", "my ", "out of ", "all ", "every "] {
            if let Some(rest) = name.strip_prefix(lead) {
                all |= matches!(lead, "all " | "every ");
                name = rest.trim_start();
            }
        }
        for tail in [" windows", " window", " app", " apps", " application", " program"] {
            if let Some(rest) = name.strip_suffix(tail) {
                all |= tail == " windows" || tail == " apps";
                name = rest.trim_end();
            }
        }
        if name == before {
            break;
        }
    }
    let on_screen = name.split_whitespace().any(|t| ON_SCREEN_WORDS.contains(&t));
    if name.is_empty() || on_screen || name.split_whitespace().count() > 3 {
        return None;
    }
    Some((name.to_string(), all))
}

/// Whether a window (its process and title) belongs to the app called `name`. Stricter than
/// "switch to": a wrong guess closes somebody's work, so "code" must not match a terminal
/// titled "Claude Code". The process name ("notepad" for notepad.exe) or the app part of the
/// title ("Untitled - Notepad", "Inbox – Outlook") has to be the name.
pub fn names_window(name: &str, process: &str, title: &str) -> bool {
    let squash = |s: &str| s.to_ascii_lowercase().chars().filter(|c| c.is_alphanumeric()).collect::<String>();
    let want = squash(name);
    if want.len() < 2 {
        return false;
    }
    let stem = process.rsplit(['\\', '/']).next().unwrap_or(process);
    let stem = stem.get(..stem.len().saturating_sub(4)).filter(|_| stem.to_ascii_lowercase().ends_with(".exe")).unwrap_or(stem);
    if squash(stem) == want {
        return true;
    }
    let app_part = [" - ", " \u{2013} ", " \u{2014} "]
        .iter()
        .filter_map(|sep| title.rfind(sep).map(|i| &title[i + sep.len()..]))
        .min_by_key(|tail| tail.len())
        .unwrap_or(title);
    squash(app_part) == want || squash(title) == want
}

/// "close notepad": its windows when one is open; "Notepad is not open" when it is an app of
/// this PC without a window; anything else ("close the sidebar") is not ours.
fn close_plan(prompt: &str) -> Result<Option<ReflexPlan>, String> {
    let Some((said, all)) = close_request(prompt) else {
        return Ok(None);
    };
    let windows = crate::ground::list_all_windows(&[]);
    let open_of = |n: &str| windows.iter().filter(|w| names_window(n, &w.process, &w.title)).count();
    // The name as said ("vs code"), then the app's own name ("Visual Studio Code"): either one
    // may be what its windows are called.
    let found = match crate::apps::find(&said, crate::apps::STRONG_MATCH) {
        crate::apps::Lookup::Found(app) => Some(app.name),
        _ => None,
    };
    let well_known = well_known_app(&said).map(|(full, label)| (full.to_string(), label.to_string()));
    let mut names = vec![said.clone()];
    names.extend(found.iter().cloned());
    if let Some((full, label)) = &well_known {
        names.push(full.clone());
        names.push(label.clone());
    }
    let (name, open) = names
        .iter()
        .map(|n| (n.clone(), open_of(n)))
        .find(|(_, o)| *o > 0)
        .unwrap_or((said.clone(), 0));
    let label = match (found, well_known) {
        (Some(n), _) => n,
        (None, Some((_, label))) => label,
        (None, None) if open > 0 => said
            .split_whitespace()
            .map(|w| {
                let mut c = w.chars();
                c.next().map(|f| f.to_uppercase().chain(c).collect::<String>()).unwrap_or_default()
            })
            .collect::<Vec<_>>()
            .join(" "),
        (None, None) => return Ok(None),
    };
    if open == 0 {
        return Err(format!("{label} is not open"));
    }
    let n = if all { open } else { 1 };
    Ok(Some(ReflexPlan {
        summary: if n > 1 { format!("Closed {n} {label} windows") } else { format!("Closed {label}") },
        actions: vec![Action::CloseWindow { app: name, all }],
    }))
}

fn split_first_step(raw: &str) -> Option<(&str, &str)> {
    let lower = raw.to_ascii_lowercase();
    let (idx, len) = [", and then ", " and then ", ", then ", " then ", ", and ", " and ", ", "]
        .iter()
        .filter_map(|sep| lower.find(sep).map(|i| (i, sep.len())))
        .min_by_key(|(i, _)| *i)?;
    let first = raw[..idx].trim();
    let rest = raw[idx + len..].trim();
    (!first.is_empty() && !rest.is_empty()).then_some((first, rest))
}

/// Search-results URL prefix of a site, by the label `known_site_url` gives it.
fn site_search_base(label: &str) -> Option<&'static str> {
    Some(match label {
        "YouTube" => "https://www.youtube.com/results?search_query=",
        "Google" => "https://www.google.com/search?q=",
        "GitHub" => "https://github.com/search?q=",
        "Reddit" => "https://www.reddit.com/search/?q=",
        "Amazon" => "https://www.amazon.com/s?k=",
        "Wikipedia" => "https://en.wikipedia.org/w/index.php?search=",
        "Google Maps" => "https://www.google.com/maps/search/",
        "X" => "https://x.com/search?q=",
        "Hugging Face" => "https://huggingface.co/models?search=",
        "Stack Overflow" => "https://stackoverflow.com/search?q=",
        _ => return None,
    })
}

/// "open X and <one simple thing>" settled without a model:
/// "open notepad and type hello world", "open youtube and search for lofi",
/// "open settings then maximize". A small local model takes 30 s and several tries for these
/// (it typed "hello world" five times); the steps themselves are all reflexes.
fn plan_chain(raw: &str) -> Result<Option<ReflexPlan>, String> {
    let Some((first, rest)) = split_first_step(raw) else {
        return Ok(None);
    };
    let Some(req) = open_request(first) else {
        return Ok(None);
    };
    let rest_clean = rest.trim_end_matches(['.', '!', '?']).trim();
    let rest_low = rest_clean.to_ascii_lowercase();

    // "open youtube and search for cats" is one URL.
    if let Some((label, _)) = known_site_url(&req.name)
        && let Some(base) = site_search_base(label)
    {
        for verb in ["search for ", "search ", "look up ", "look for ", "find ", "play "] {
            if let Some(q) = rest_low.strip_prefix(verb) {
                let q = rest_clean[rest_clean.len() - q.len()..].trim();
                if q.is_empty() || q.len() > 200 {
                    return Ok(None);
                }
                return Ok(Some(ReflexPlan {
                    summary: format!("Searched {label} for {q:?}"),
                    actions: vec![Action::OpenApp {
                        target: format!("{base}{}", encode_query(q)),
                    }],
                }));
            }
        }
    }

    // What follows the open: typed text (taken verbatim, it may contain "and"), or one hotkey.
    // Only the explicit "type": "write a letter to my landlord" is a job for the model.
    let (mut follow, said): (Vec<Action>, String) = if let Some(t) = rest_low.strip_prefix("type ") {
        let mut text = &rest_clean[rest_clean.len() - t.len()..];
        let mut enter = false;
        for tail in [" and press enter", " then press enter", " and hit enter", " then hit enter"] {
            if text.to_ascii_lowercase().ends_with(tail) {
                text = &text[..text.len() - tail.len()];
                enter = true;
            }
        }
        let text = text.trim().trim_matches('"').to_string();
        if text.is_empty() {
            return Ok(None);
        }
        let said = format!("typed {text:?}");
        let mut acts = vec![Action::Type { text }];
        if enter {
            acts.push(Action::Keys { combo: "enter".into() });
        }
        (acts, said)
    } else {
        match try_match(rest_clean) {
            Some(p) if p.actions.iter().all(|a| matches!(a, Action::Keys { .. })) => {
                let said = p.summary.to_lowercase();
                (p.actions, said)
            }
            _ => return Ok(None),
        }
    };

    let target = match app_before_site(&req).or_else(|| static_target(&req)) {
        Some(t) => t,
        None => match installed_target(&req)? {
            Some(t) => t,
            None => return Ok(None),
        },
    };
    // Keys typed at a page that is still loading go nowhere useful: leave web pages to the model.
    if target.web {
        return Ok(None);
    }
    let mut actions = vec![target.action, Action::WaitOpened { timeout_ms: 10_000 }];
    actions.append(&mut follow);
    Ok(Some(ReflexPlan {
        summary: format!("Opened {}, {said}", target.label),
        actions,
    }))
}

/// Smart Pre-Launch Prefix Extractor:
/// For multi-step prompts like `"Open Settings and check Windows Update"` or
/// `"Go to github.com and search for rust"`, extracts the instant local launch + `wait_for`
/// step (~150 ms) and returns the remaining sub-task for the vision model, saving 2-3 VLM turns!
/// `Err` is a definite answer for the user ("Chrome is not installed").
pub fn extract_launch_prefix(prompt: &str) -> Result<Option<(ReflexPlan, String)>, String> {
    let stripped = strip_conversational_wrappers(prompt);
    // The first "and"/"then" ends the launch: "open notepad and type hi then save" launches
    // Notepad (it used to split at "then", leaving "open notepad and type hi" to the model).
    let Some((first, rest)) = split_first_step(stripped.trim()) else {
        return Ok(None);
    };
    let Some(req) = open_request(first) else {
        return Ok(None);
    };
    let target = match app_before_site(&req).or_else(|| static_target(&req)) {
        Some(t) => t,
        None => match installed_target(&req)? {
            Some(t) => t,
            None => return Ok(None),
        },
    };

    let label = target.label.clone();
    let mut actions = vec![target.action.clone()];
    let handoff = if target.web {
        // The page is in front (or 5 s passed) before the model looks at the screen.
        actions.push(Action::WaitOpened { timeout_ms: 5_000 });
        actions.push(Action::Wait { ms: 400 });
        match &target.action {
            Action::OpenApp { target: url } if *url != label => {
                format!("On {label} ({url}, now opening in browser): {rest}")
            }
            _ => format!("On {label} (now opening in browser): {rest}"),
        }
    } else {
        // A cold start of a big app takes seconds: the model must not start on the old screen.
        actions.push(Action::WaitOpened { timeout_ms: 10_000 });
        format!("In {label} (now open): {rest}")
    };
    Ok(Some((
        ReflexPlan {
            summary: format!("Pre-{} {label}", if target.web { "opened" } else { "launched" }),
            actions,
        },
        handoff,
    )))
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
    fn thanks_and_please_are_typed_when_they_are_the_text() {
        for (said, text) in [("type thank you", "thank you"), ("please type thanks", "thanks"), ("type yes please and press enter", "yes please")] {
            let plan = try_match(said).unwrap_or_else(|| panic!("{said}"));
            assert_eq!(plan.actions[0], Action::Type { text: text.into() }, "{said}");
        }
        assert!(try_match("open youtube please").is_some());
    }

    /// However "open edge" is typed, said or heard, it opens Edge; what is no app is never one.
    #[test]
    fn open_edge_opens_edge_however_it_comes_out() {
        for said in [
            "open edge", "Open Edge.", "open egde", "open hedge", "open age", "open ledge", "opened edge", "ok open edge", "um open edge please",
            "so can you open edge for me", "I want you to open Edge", "edge", "Edge.", "let's open edge", "open, edge", "Open, Edge.",
            "please open up microsoft edge", "okay clippy open edge", "Open Edge. Open Edge.", "open edge, open edge", "Open edge, please.", "Open Edge,",
        ] {
            let got = plan(said);
            // a PC without Edge says so
            let edge = matches!(&got, Ok(Some(p)) if p.summary.contains("Edge")) || matches!(&got, Err(e) if e.contains("Edge"));
            assert!(edge, "{said}: {got:?}");
        }
        for (said, meant) in [("open you tube", "YouTube"), ("go to utube", "YouTube"), ("open calculater", "Calculator"), ("open note pad", "Notepad"), ("open file explore", "File Explorer")] {
            assert!(matches!(plan(said), Ok(Some(p)) if p.summary == format!("Opened {meant}")), "{said}");
        }
        for other in ["open penguin", "open the door", "open this link", "open the last email", "penguin", "and then he said", "go to bed"] {
            assert!(matches!(plan(other), Ok(None)), "{other}: {:?}", plan(other));
        }
    }

    /// Said to it for real, or meant the same: none of these needs a model, and the model got
    /// most of them wrong ("Open Netflix", it answered, and opened nothing).
    #[test]
    fn everyday_commands_need_no_model() {
        let does = |said: &str| match plan(said) {
            Ok(Some(p)) => match &p.actions[0] {
                Action::Keys { combo } => format!("{combo} x{}", p.actions.len()),
                Action::OpenApp { target } => target.clone(),
                other => format!("{other:?}"),
            },
            other => format!("{other:?}"),
        };
        for (said, meant) in [
            ("turn the volume down", "volumedown x5"),
            ("Turn it up a bit.", "volumeup x2"),
            ("make it louder", "volumeup x5"),
            ("turn the music down a lot", "volumedown x15"),
            ("raise the volume", "volumeup x5"),
            ("pause the music", "mediaplay x1"),
            ("skip this song", "medianext x1"),
            ("scroll down a bit", "ScrollFront { dy: -3, dx: 0 }"),
            ("make the text bigger", "ctrl+plus x2"),
            ("put this window on the left", "win+left x1"),
            ("move this to the right", "win+right x1"),
            ("make this full screen", "f11 x1"),
            ("close this window", "alt+f4 x1"),
            ("show me my desktop", "win+d x1"),
            ("go to the last tab", "ctrl+9 x1"),
            ("select all and copy it", "ctrl+a x2"),
            ("lock my computer", "Lock"),
            ("turn on dark mode", "DarkMode(true)"),
            ("turn the brightness down", "ms-settings:display"),
            ("I want to watch Netflix", "https://www.netflix.com"),
            ("play some lofi", "https://www.youtube.com/results?search_query=lofi"),
            ("look up flights to seattle", "https://www.google.com/search?q=flights+to+seattle"),
            ("what's the weather", "https://www.google.com/search?q=what%27s+the+weather"),
        ] {
            assert_eq!(does(said), meant, "{said}");
            assert_eq!(classify_intent(said), Intent::Action, "{said}");
        }
        let several = plan("open Notepad, YouTube and Settings").unwrap().unwrap();
        assert_eq!((several.summary.as_str(), several.actions.len()), ("Opened Notepad, YouTube, Settings", 3));
        for other in ["open notepad and write a poem", "play the first video", "watch this", "put on a hat", "look up the invoice in my mail", "what is this page about", "make it a list"] {
            assert_eq!(plan(other), Ok(None), "{other}");
        }
    }

    #[test]
    fn the_clock_and_windows_switches_are_known() {
        assert_eq!((clock_time(0, 5), clock_time(12, 0), clock_time(21, 42)), ("12:05 AM".into(), "12:00 PM".into(), "9:42 PM".into()));
        assert_eq!(clock_date(2, 12, 22), "Tuesday, December 22");
        assert!(clock_answer("Hey Clippy, what time is it?").is_some() && clock_answer("what time is the meeting").is_none());
        assert_eq!(settings_task("Turn on Bluetooth.").as_deref(), Some("open bluetooth settings and turn on bluetooth"));
        assert_eq!(settings_task("turn the wifi off").as_deref(), Some("open wifi settings and turn off wifi"));
        assert_eq!(settings_task("set a timer for 5 minutes").as_deref(), Some("open clock and set a timer for 5 minutes"));
        assert_eq!(settings_task("turn on the preview pane"), None);
        assert!(is_stop("Never mind.") && is_stop("Clippy, stop!") && !is_stop("stop the music"));
    }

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

        let g = try_match("go to github.com/rust-lang").unwrap();
        assert!(matches!(&g.actions[0], Action::OpenApp { target } if target == "https://github.com/rust-lang"));

        let s = try_match("scroll down").unwrap();
        assert!(matches!(&s.actions[0], Action::ScrollFront { dy: -6, dx: 0 }));
    }

    #[test]
    fn leaves_multistep_prompts_to_the_model() {
        assert!(try_match("open settings and turn on dark mode").is_none());
        assert!(try_match("click the blue submit button").is_none());
    }

    #[test]
    fn extracts_prelaunch_prefix_for_multistep_tasks() {
        let (plan, rest) = extract_launch_prefix("Open Settings and check Windows Update")
            .unwrap()
            .unwrap();
        assert!(matches!(&plan.actions[0], Action::OpenApp { target } if target == "ms-settings:"));
        assert!(matches!(&plan.actions[1], Action::WaitOpened { .. }));
        assert!(rest.contains("check Windows Update"));

        let (plan, rest) = extract_launch_prefix("open up youtube and then search for cats")
            .unwrap()
            .unwrap();
        assert!(matches!(&plan.actions[0], Action::OpenApp { target } if target == "https://www.youtube.com"));
        assert!(rest.contains("https://www.youtube.com") && rest.ends_with("search for cats"));
    }

    fn opens(prompt: &str) -> String {
        match try_match(prompt).map(|p| p.actions) {
            Some(a) => match &a[0] {
                Action::OpenApp { target } => target.clone(),
                other => format!("{other:?}"),
            },
            None => "-".into(),
        }
    }

    #[test]
    fn open_is_understood_the_way_people_say_it() {
        // Every one of these went to the vision model (12-17 s, nothing opened) before 0.9.0.
        assert_eq!(opens("open the calculator"), "calc.exe");
        assert_eq!(opens("open up notepad"), "notepad.exe");
        assert_eq!(opens("run notepad"), "notepad.exe");
        assert_eq!(opens("pull up the calculator"), "calc.exe");
        assert_eq!(opens("open notepad app"), "notepad.exe");
        assert_eq!(opens("open the settings app"), "ms-settings:");
        assert_eq!(opens("open a new notepad window"), "notepad.exe");
        assert_eq!(opens("launch the terminal"), "wt.exe");
        assert_eq!(opens("open my downloads folder"), "shell:Downloads");
        assert_eq!(opens("open the documents folder"), "shell:Personal");
        assert_eq!(opens("show me my downloads"), "shell:Downloads");
        assert_eq!(opens("Hey Clippy, could you fire up the task manager for me?"), "taskmgr.exe");
        assert_eq!(opens("open my music folder"), "shell:My Music");
        assert_eq!(opens("open bluetooth settings"), "ms-settings:bluetooth");
        assert_eq!(opens("go to the display settings"), "ms-settings:display");
        assert_eq!(opens("open windows update settings"), "ms-settings:windowsupdate");
        // "docs" alone is the site; with "my"/"folder" it is the folder.
        assert_eq!(opens("open docs"), "https://docs.google.com");
        assert_eq!(opens("open my docs folder"), "shell:Personal");

        let req = open_request("Open up the KiCad app, please").unwrap();
        assert_eq!((req.name.as_str(), req.strong), ("kicad", true));
        assert_eq!(open_request("open chrome browser").unwrap().name, "chrome");
        assert_eq!(open_request("open my web browser").unwrap().name, "browser");
        assert!(!open_request("go to spotify").unwrap().strong);
        assert!(open_request("open settings and turn on dark mode").is_none());

        let start = try_match("open the start menu").unwrap();
        assert!(matches!(&start.actions[0], Action::Keys { combo } if combo == "win"));
        let tab = try_match("open a new tab").unwrap();
        assert!(matches!(&tab.actions[0], Action::Keys { combo } if combo == "ctrl+t"));
    }

    #[test]
    fn open_then_one_simple_step_needs_no_model() {
        let p = plan("open notepad and type hello world").unwrap().unwrap();
        assert!(matches!(&p.actions[0], Action::OpenApp { target } if target == "notepad.exe"));
        assert!(matches!(&p.actions[1], Action::WaitOpened { .. }));
        assert!(matches!(&p.actions[2], Action::Type { text } if text == "hello world"));
        assert_eq!(p.actions.len(), 3);

        // Typed text is taken whole, "and" included; a trailing "press enter" is a key.
        let p = plan("Open Notepad, then type Salt and Pepper and press enter").unwrap().unwrap();
        assert!(matches!(&p.actions[2], Action::Type { text } if text == "Salt and Pepper"));
        assert!(matches!(&p.actions[3], Action::Keys { combo } if combo == "enter"));

        let p = plan("open youtube and search for lofi beats").unwrap().unwrap();
        assert_eq!(p.actions.len(), 1);
        assert!(matches!(&p.actions[0], Action::OpenApp { target }
            if target == "https://www.youtube.com/results?search_query=lofi+beats"));

        let p = plan("open settings and maximize").unwrap().unwrap();
        assert!(matches!(&p.actions[2], Action::Keys { combo } if combo == "win+up"));

        // Anything that needs eyes still goes to the model (after the instant launch).
        assert_eq!(plan("open settings and turn on dark mode"), Ok(None));
        assert_eq!(plan("open notepad and write a letter to my landlord"), Ok(None));
        assert_eq!(plan("open youtube and press f"), Ok(None));
        assert!(extract_launch_prefix("open settings and turn on dark mode").unwrap().is_some());
    }

    fn typed(prompt: &str) -> Option<(String, bool)> {
        let p = try_match(prompt)?;
        let text = match &p.actions[0] {
            Action::Type { text } => text.clone(),
            _ => return None,
        };
        let enter = matches!(p.actions.get(1), Some(Action::Keys { combo }) if combo == "enter");
        Some((text, enter))
    }

    #[test]
    fn typed_text_keeps_its_ands_and_commas() {
        assert_eq!(typed("type salt and pepper"), Some(("salt and pepper".into(), false)));
        assert_eq!(typed("type Hello, world"), Some(("Hello, world".into(), false)));
        assert_eq!(typed("type rock and roll and press enter"), Some(("rock and roll".into(), true)));
        assert_eq!(typed(r#"type "click and save""#), Some(("click and save".into(), false)));
        // A second command is not text.
        assert_eq!(typed("type hello and click send"), None);
        assert_eq!(typed("type hello, then save"), None);
        assert_eq!(typed("type hi then press tab"), None);
    }

    #[test]
    fn keys_are_understood_as_said() {
        let key = |p: &str| match try_match(p).map(|p| p.actions) {
            Some(a) => match &a[0] {
                Action::Keys { combo } => combo.clone(),
                other => format!("{other:?}"),
            },
            None => "-".into(),
        };
        assert_eq!(key("press the enter key"), "enter");
        assert_eq!(key("press page down"), "pagedown");
        assert_eq!(key("press control shift t"), "control+shift+t");
        assert_eq!(key("hit ctrl + c"), "ctrl+c");
        assert_eq!(key("press the down arrow"), "down");
        assert_eq!(key("go full screen"), "f11");
        assert_eq!(key("minimize everything"), "win+m");
        assert_eq!(key("turn the volume up"), "volumeup");
        assert_eq!(key("open the emoji picker"), "win+.");
        assert_eq!(key("press the road"), "-");
        assert_eq!(crate::actions::spoken_combo("control and c").as_deref(), Some("control+c"));
        assert_eq!(crate::actions::spoken_combo("tab and enter"), None, "two keys in turn are not one chord");
        let s = try_match("scroll right").unwrap();
        assert!(matches!(&s.actions[0], Action::ScrollFront { dy: 0, dx: 6 }));
    }

    #[test]
    fn close_names_the_app_not_any_window_that_mentions_it() {
        assert_eq!(close_request("close notepad"), Some(("notepad".into(), false)));
        assert_eq!(close_request("Please quit Spotify"), Some(("spotify".into(), false)));
        assert_eq!(close_request("close all the chrome windows"), Some(("chrome".into(), true)));
        assert_eq!(close_request("close this"), None);
        assert_eq!(close_request("close the first tab"), None);
        assert_eq!(close_request("close notepad and open paint"), None);
        assert!(names_window("notepad", "Notepad.exe", "Untitled - Notepad"));
        assert!(names_window("chrome", "chrome.exe", "Inbox - Gmail - Google Chrome"));
        assert!(names_window("outlook", "olk.exe", "Inbox \u{2013} Outlook"));
        assert!(names_window("task manager", "Taskmgr.exe", "Task Manager"));
        assert!(!names_window("code", "WindowsTerminal.exe", "Claude Code"));
        assert!(!names_window("note", "notepad.exe", "Untitled - Notepad"));
    }

    #[test]
    fn the_first_and_ends_the_launch() {
        let (plan, rest) = extract_launch_prefix("open settings and turn on bluetooth then close it")
            .unwrap()
            .unwrap();
        assert!(matches!(&plan.actions[0], Action::OpenApp { target } if target == "ms-settings:"));
        assert!(rest.ends_with("turn on bluetooth then close it"));
        let (plan, _) = extract_launch_prefix("open notepad, type hello then save it").unwrap().unwrap();
        assert!(matches!(&plan.actions[0], Action::OpenApp { target } if target == "notepad.exe"));
    }

    #[test]
    fn settings_pages_and_folders_are_allowlisted_but_arbitrary_uris_are_not() {
        assert!(is_allowlisted_app_target("ms-settings:"));
        assert!(is_allowlisted_app_target("ms-settings:network-wifi"));
        assert!(is_allowlisted_app_target("shell:My Pictures"));
        assert!(!is_allowlisted_app_target("ms-settings:display&calc.exe"));
        assert!(!is_allowlisted_app_target("ms-settings:display?x=1"));
        assert!(!is_allowlisted_app_target("shell:AppsFolder\\evil"));
        assert!(!is_allowlisted_app_target("cmd.exe"));
        assert!(!is_allowlisted_app_target("powershell.exe"));
    }

    #[test]
    fn rejects_shell_metachar_urls_and_handles_uppercase_scheme() {
        assert!(try_match("open https://example.com&calc.exe").is_none());
        assert!(try_match("go to a.com/&calc.exe").is_none());
        let p = try_match("Open HTTPS://Example.com").unwrap();
        assert!(matches!(&p.actions[0], Action::OpenApp { target } if target == "HTTPS://Example.com"));
    }
}

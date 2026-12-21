//! Installed-app lookup and verified launching.
//!
//! "open <anything>" resolves against the Start menu's own list (`shell:AppsFolder`: every
//! desktop shortcut and Store app, the same list Start search shows), so an app does not have
//! to be in a built-in table to open. Every launch goes through `ShellExecuteExW` and reports
//! what the shell actually answered, so "Opened X" is only said when X opened.

use std::sync::{Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::HWND;
use windows::Win32::System::Com::{
    COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE, CoInitializeEx, CoTaskMemFree,
    CoUninitialize,
};
use windows::Win32::UI::Shell::{
    ASSOCF_NONE, ASSOCSTR_FRIENDLYAPPNAME, AssocQueryStringW, BHID_EnumItems, FOLDERID_AppsFolder,
    IEnumShellItems, IShellItem, KF_FLAG_DEFAULT, SEE_MASK_FLAG_NO_UI, SEE_MASK_NOASYNC,
    SHELLEXECUTEINFOW, SHGetKnownFolderItem, SIGDN, SIGDN_NORMALDISPLAY,
    SIGDN_PARENTRELATIVEPARSING, ShellExecuteExW,
};
use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
use windows::core::{PCWSTR, PWSTR};

/// One Start menu entry: what the user calls it and the id the shell launches it by.
#[derive(Clone, Debug, PartialEq)]
pub struct InstalledApp {
    pub name: String,
    /// Parsing name inside `shell:AppsFolder` (an AUMID, an exe path or a `steam://` link).
    pub id: String,
}

/// How long one enumeration of the Start menu list stays fresh.
const LIST_TTL: Duration = Duration::from_secs(120);
/// A launch normally answers in well under 200 ms. Past this the shell is still working
/// (cold start, UAC prompt) and the launch is reported as started.
const LAUNCH_WAIT: Duration = Duration::from_millis(3_000);

/// Scores at or above this are a confident name match ("kicad" for "KiCad 10.0").
pub const STRONG_MATCH: u32 = 94;
/// Lowest score that still opens something ("calc" for "Calculator").
pub const WEAK_MATCH: u32 = 60;

#[derive(Clone, Debug, PartialEq)]
pub enum Lookup {
    Found(InstalledApp),
    /// Several different apps fit equally well: their names, best first.
    Ambiguous(Vec<String>),
    None,
}

impl Lookup {
    pub fn found(self) -> Option<InstalledApp> {
        match self {
            Lookup::Found(app) => Some(app),
            _ => None,
        }
    }
}

struct ComApartment(bool);
impl ComApartment {
    fn enter() -> Self {
        // S_FALSE (already initialised on this thread) still needs a matching uninitialise;
        // RPC_E_CHANGED_MODE (thread is MTA) must not be balanced.
        let hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) };
        Self(hr.is_ok())
    }
}
impl Drop for ComApartment {
    fn drop(&mut self) {
        if self.0 {
            unsafe { CoUninitialize() };
        }
    }
}

fn take_pwstr(p: PWSTR) -> String {
    if p.is_null() {
        return String::new();
    }
    let s = unsafe { p.to_string() }.unwrap_or_default();
    unsafe { CoTaskMemFree(Some(p.0 as *const _)) };
    s
}

fn display_name(item: &IShellItem, kind: SIGDN) -> String {
    unsafe { item.GetDisplayName(kind) }.map(take_pwstr).unwrap_or_default()
}

/// Documentation links, uninstallers and web shortcuts sit in the Start menu next to the
/// apps. Nobody means them by "open <app>".
fn is_launchable_entry(name: &str, id: &str) -> bool {
    let n = name.trim().to_ascii_lowercase();
    let i = id.trim().to_ascii_lowercase();
    if n.is_empty() || i.is_empty() {
        return false;
    }
    if n.starts_with("uninstall") || i.starts_with("http://") || i.starts_with("https://") {
        return false;
    }
    const DOC_EXT: &[&str] = &[".url", ".chm", ".html", ".htm", ".pdf", ".txt", ".rtf", ".md"];
    !DOC_EXT.iter().any(|e| i.ends_with(e))
}

fn enumerate_apps() -> Result<Vec<InstalledApp>, String> {
    let _com = ComApartment::enter();
    let mut out = Vec::with_capacity(256);
    unsafe {
        let folder: IShellItem = SHGetKnownFolderItem(&FOLDERID_AppsFolder, KF_FLAG_DEFAULT, None)
            .map_err(|e| format!("apps folder: {}", e.message()))?;
        let items: IEnumShellItems = folder
            .BindToHandler(None, &BHID_EnumItems)
            .map_err(|e| format!("apps folder list: {}", e.message()))?;
        loop {
            let mut slot: [Option<IShellItem>; 1] = [None];
            let mut fetched = 0u32;
            if items.Next(&mut slot, Some(&mut fetched)).is_err() || fetched == 0 {
                break;
            }
            let Some(item) = slot[0].take() else { break };
            let name = display_name(&item, SIGDN_NORMALDISPLAY);
            let id = display_name(&item, SIGDN_PARENTRELATIVEPARSING);
            if is_launchable_entry(&name, &id) {
                out.push(InstalledApp { name, id });
            }
        }
    }
    Ok(out)
}

type AppList = std::sync::Arc<Vec<InstalledApp>>;

#[derive(Default)]
struct CacheState {
    list: Option<(Instant, AppList)>,
    /// An enumeration is running: a caller with nothing to show waits for it instead of
    /// starting a second one (the prewarm and the first command used to race, 2 x 200-600 ms).
    busy: bool,
}

struct AppCache {
    state: Mutex<CacheState>,
    done: std::sync::Condvar,
}

fn cache() -> &'static AppCache {
    static CACHE: OnceLock<AppCache> = OnceLock::new();
    CACHE.get_or_init(|| AppCache { state: Mutex::new(CacheState::default()), done: std::sync::Condvar::new() })
}

/// What a caller does with the cache as it stands.
#[derive(Debug, PartialEq, Eq)]
enum Use {
    /// Fresh: use it.
    Fresh,
    /// Old: use it now and refresh it behind the caller's back.
    StaleRefresh,
    /// Old, and a refresh is already running: use it.
    Stale,
    /// Nothing yet: enumerate (or wait for the enumeration that runs).
    Cold,
}

fn cache_use(age: Option<Duration>, busy: bool) -> Use {
    match age {
        Some(a) if a < LIST_TTL => Use::Fresh,
        Some(_) if busy => Use::Stale,
        Some(_) => Use::StaleRefresh,
        None => Use::Cold,
    }
}

/// Enumerate on a worker so the caller's COM apartment (UIA, WinRT) is never touched.
fn enumerate_on_worker() -> Vec<InstalledApp> {
    std::thread::Builder::new()
        .name("clappy-apps".into())
        .spawn(enumerate_apps)
        .ok()
        .and_then(|h| h.join().ok())
        .and_then(Result::ok)
        .unwrap_or_default()
}

/// Enumerate now and store the result. The caller has set `busy`.
fn refresh_now() -> AppList {
    let list = std::sync::Arc::new(enumerate_on_worker());
    let c = cache();
    let mut g = c.state.lock().unwrap_or_else(|e| e.into_inner());
    g.busy = false;
    if !list.is_empty() {
        g.list = Some((Instant::now(), list.clone()));
    }
    let out = if list.is_empty() { g.list.as_ref().map_or(list, |(_, l)| l.clone()) } else { list };
    drop(g);
    c.done.notify_all();
    out
}

fn age_of_list() -> Option<Duration> {
    let g = cache().state.lock().unwrap_or_else(|e| e.into_inner());
    g.list.as_ref().map(|(at, _)| at.elapsed())
}

/// The Start menu's app list. An old list (over two minutes) is answered at once and
/// refreshed in the background, so no command waits the 200-600 ms an enumeration takes;
/// [`find`] enumerates again on a miss, so a just-installed app is still found.
pub fn installed_apps() -> AppList {
    let c = cache();
    let mut g = c.state.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let age = g.list.as_ref().map(|(at, _)| at.elapsed());
        match cache_use(age, g.busy) {
            Use::Fresh | Use::Stale => return g.list.as_ref().map(|(_, l)| l.clone()).unwrap_or_default(),
            Use::StaleRefresh => {
                g.busy = true;
                let list = g.list.as_ref().map(|(_, l)| l.clone()).unwrap_or_default();
                drop(g);
                let spawned = std::thread::Builder::new().name("clappy-apps-refresh".into()).spawn(|| {
                    refresh_now();
                });
                if spawned.is_err() {
                    let mut g = c.state.lock().unwrap_or_else(|e| e.into_inner());
                    g.busy = false;
                }
                return list;
            }
            Use::Cold if g.busy => {
                g = c.done.wait(g).unwrap_or_else(|e| e.into_inner());
                // Woken with still nothing (the Start menu could not be read): read it here.
                if g.list.is_none() && !g.busy {
                    g.busy = true;
                    drop(g);
                    return refresh_now();
                }
            }
            Use::Cold => {
                g.busy = true;
                drop(g);
                return refresh_now();
            }
        }
    }
}

/// Fill the cache off-thread so the first "open ..." of a long-running session is instant.
pub fn prewarm() {
    let _ = std::thread::Builder::new()
        .name("clappy-apps-warm".into())
        .spawn(|| {
            let _ = installed_apps();
        });
}

/// A list younger than this is not read again on a miss: "open the first link" said twice
/// costs one enumeration, not two.
const RECHECK_AFTER: Duration = Duration::from_secs(20);

/// Lowercase alphanumeric words: "7-Zip File Manager" -> ["7", "zip", "file", "manager"].
fn tokens(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !(c.is_alphanumeric() || c == '+' || c == '#'))
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect()
}

/// Version numbers and architecture tags are not part of what people call an app.
fn is_noise_token(t: &str) -> bool {
    let digits = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit());
    digits(t) || t.strip_suffix("bit").is_some_and(digits) || matches!(t, "bit" | "x64" | "x86" | "wow")
}

fn core_tokens(full: &[String]) -> Vec<String> {
    let core: Vec<String> = full.iter().filter(|t| !is_noise_token(t)).cloned().collect();
    if core.is_empty() { full.to_vec() } else { core }
}

/// The most telling word of an app's name, to find its window by title or process:
/// "KiCad 10.0" -> "kicad", "7-Zip File Manager" -> "manager".
pub fn window_hint(name: &str) -> String {
    core_tokens(&tokens(name))
        .into_iter()
        .filter(|t| t.len() >= 3)
        .max_by_key(String::len)
        .unwrap_or_else(|| name.to_lowercase())
}

/// How well `query` (what the user said) names the app called `name`. `None` = not at all.
pub fn match_score(query: &str, name: &str) -> Option<u32> {
    let q = tokens(query);
    if q.is_empty() {
        return None;
    }
    let full = tokens(name);
    if full.is_empty() {
        return None;
    }
    let core = core_tokens(&full);
    if q == full {
        return Some(100);
    }
    if q == core {
        return Some(96);
    }
    let qs = q.concat();
    let full_s = full.concat();
    let core_s = core.concat();
    if qs == full_s || qs == core_s {
        return Some(STRONG_MATCH);
    }
    // Longer names lose to shorter ones: "kicad" means "KiCad", not "KiCad Command Prompt".
    let extra = (core.len().saturating_sub(q.len()).min(8) as u32) * 2;
    if q.iter().all(|t| full.contains(t)) {
        return Some(80 - extra);
    }
    if qs.len() >= 3 && (full_s.starts_with(&qs) || core_s.starts_with(&qs)) {
        return Some(70 - extra);
    }
    if q.iter().all(|t| t.len() >= 4 && full.iter().any(|n| n.starts_with(t.as_str()))) {
        return Some(WEAK_MATCH + 4 - extra.min(4));
    }
    None
}

/// Best match for `query` among `apps`, scoring at least `min_score`.
pub fn best_match(query: &str, apps: &[InstalledApp], min_score: u32) -> Lookup {
    let mut scored: Vec<(u32, &InstalledApp)> = apps
        .iter()
        .filter_map(|a| match_score(query, &a.name).map(|s| (s, a)))
        .filter(|(s, _)| *s >= min_score)
        .collect();
    if scored.is_empty() {
        return Lookup::None;
    }
    // Best score first; among equals the shortest name ("Windows PowerShell" before its x86 twin).
    scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.name.len().cmp(&b.1.name.len())));
    let top = scored[0].0;
    let mut names: Vec<String> = Vec::new();
    let mut cores: Vec<Vec<String>> = Vec::new();
    for (s, a) in &scored {
        if *s != top {
            break;
        }
        let core = core_tokens(&tokens(&a.name));
        if !cores.contains(&core) {
            cores.push(core);
            names.push(a.name.clone());
        }
    }
    if names.len() > 1 {
        names.truncate(4);
        return Lookup::Ambiguous(names);
    }
    Lookup::Found(scored[0].1.clone())
}

/// Look `query` up in this PC's Start menu.
pub fn find(query: &str, min_score: u32) -> Lookup {
    best_match(query, &installed_apps(), min_score)
}

/// [`find`] for an answer the user will be told ("KiCad is not installed"): a miss on a list
/// that is not brand new reads the Start menu again, the app may have been installed since.
pub fn find_or_recheck(query: &str, min_score: u32) -> Lookup {
    let hit = find(query, min_score);
    if hit != Lookup::None || age_of_list().is_none_or(|a| a < RECHECK_AFTER) {
        return hit;
    }
    {
        let c = cache();
        let mut g = c.state.lock().unwrap_or_else(|e| e.into_inner());
        while g.busy {
            g = c.done.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        // Another caller refreshed it while this one waited.
        if g.list.as_ref().is_some_and(|(at, _)| at.elapsed() < RECHECK_AFTER) {
            let list = g.list.as_ref().map(|(_, l)| l.clone()).unwrap_or_default();
            drop(g);
            return best_match(query, &list, min_score);
        }
        g.busy = true;
    }
    best_match(query, &refresh_now(), min_score)
}

/// The app that opens web links ("Microsoft Edge"), for "open my browser".
pub fn default_browser_name() -> Option<String> {
    let assoc: Vec<u16> = "https\0".encode_utf16().collect();
    let mut buf = [0u16; 260];
    let mut len = buf.len() as u32;
    let hr = unsafe {
        AssocQueryStringW(
            ASSOCF_NONE,
            ASSOCSTR_FRIENDLYAPPNAME,
            PCWSTR(assoc.as_ptr()),
            PCWSTR::null(),
            Some(PWSTR(buf.as_mut_ptr())),
            &mut len,
        )
    };
    if hr.is_err() {
        return None;
    }
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    let name = String::from_utf16_lossy(&buf[..end]).trim().to_string();
    (!name.is_empty()).then_some(name)
}

fn shell_execute_blocking(file: &str) -> Result<(), String> {
    let _com = ComApartment::enter();
    let verb: Vec<u16> = "open\0".encode_utf16().collect();
    let wide: Vec<u16> = format!("{file}\0").encode_utf16().collect();
    let mut info = SHELLEXECUTEINFOW {
        cbSize: size_of::<SHELLEXECUTEINFOW>() as u32,
        // NO_UI: a missing app is an error for us to report, not a Windows dialog.
        // NOASYNC: this worker thread has no message loop to finish an async launch on.
        fMask: SEE_MASK_FLAG_NO_UI | SEE_MASK_NOASYNC,
        hwnd: HWND::default(),
        lpVerb: PCWSTR(verb.as_ptr()),
        lpFile: PCWSTR(wide.as_ptr()),
        nShow: SW_SHOWNORMAL.0,
        ..Default::default()
    };
    unsafe { ShellExecuteExW(&mut info) }.map_err(|e| {
        let msg = e.message();
        if msg.trim().is_empty() { format!("error {:#x}", e.code().0) } else { msg.trim().to_string() }
    })
}

/// Ask the shell to open `file` (a URL, a `ms-settings:` style link, a `shell:` folder, an
/// exe on the App Paths list) and return its real answer. Runs on a worker so a slow handoff
/// cannot stall the caller for more than [`LAUNCH_WAIT`].
pub fn shell_open(file: &str) -> Result<(), String> {
    if file.contains('\0') {
        return Err("target contains NUL byte".into());
    }
    let (tx, rx) = mpsc::channel::<Result<(), String>>();
    let owned = file.to_string();
    std::thread::Builder::new()
        .name("clappy-open".into())
        .spawn(move || {
            let _ = tx.send(shell_execute_blocking(&owned));
        })
        .map_err(|e| format!("spawn open thread: {e}"))?;
    match rx.recv_timeout(LAUNCH_WAIT) {
        Ok(res) => res,
        // Still inside ShellExecute (cold start or an elevation prompt): it is on its way.
        Err(mpsc::RecvTimeoutError::Timeout) => Ok(()),
        Err(mpsc::RecvTimeoutError::Disconnected) => Err("open thread ended without an answer".into()),
    }
}

/// Launch a Start menu entry by its id.
pub fn launch(app: &InstalledApp) -> Result<(), String> {
    shell_open(&format!("shell:AppsFolder\\{}", app.id))
        .map_err(|e| format!("Windows could not open {}: {e}", app.name))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Vec<InstalledApp> {
        [
            ("7-Zip File Manager", r"{6D80}\7-Zip\7zFM.exe"),
            ("Autodesk Fusion", "AutodeskInc.Fusion360"),
            ("Calculator", "Microsoft.WindowsCalculator_8wekyb3d8bbwe!App"),
            ("Calculator Tools 10.0", r"C:\KiCad\10.0\bin\pcb_calculator.exe"),
            ("Git Bash", "Microsoft.AutoGenerated.{0FDD}"),
            ("Git CMD", "Microsoft.AutoGenerated.{2959}"),
            ("Git GUI", r"{6D80}\Git\cmd\git-gui.exe"),
            ("ideaMaker 5.6.0", "Raise3D.ideaMaker.Release"),
            ("ideaMaker 5.6.0 (Safe Mode)", "Raise3D.ideaMaker.SafeMode"),
            ("KiCad 10.0", "Kicad.Kicad.kicad.10.0"),
            ("KiCad 10.0 Command Prompt", "Microsoft.AutoGenerated.{8474}"),
            ("Media Player", "Microsoft.ZuneMusic_8wekyb3d8bbwe!Microsoft.ZuneMusic"),
            ("Microsoft Edge", "MSEdge"),
            ("Portal 2", "steam://rungameid/620"),
            ("Sticky Notes", "Microsoft.MicrosoftStickyNotes_8wekyb3d8bbwe!App"),
            ("Terminal", "Microsoft.WindowsTerminal_8wekyb3d8bbwe!App"),
            ("Windows Media Player Legacy", "Microsoft.Windows.MediaPlayer32"),
            ("Windows PowerShell", r"{1AC1}\WindowsPowerShell\v1.0\powershell.exe"),
            ("Windows PowerShell (x86)", r"{D652}\WindowsPowerShell\v1.0\powershell.exe"),
            ("Zoom Workplace", "zoom.us.Zoom Video Meetings"),
        ]
        .iter()
        .map(|(n, i)| InstalledApp { name: n.to_string(), id: i.to_string() })
        .collect()
    }

    fn found(q: &str) -> String {
        match best_match(q, &fixture(), WEAK_MATCH) {
            Lookup::Found(a) => a.name,
            other => format!("{other:?}"),
        }
    }

    #[test]
    fn names_people_say_resolve_to_the_right_app() {
        assert_eq!(found("kicad"), "KiCad 10.0");
        assert_eq!(found("fusion"), "Autodesk Fusion");
        assert_eq!(found("7zip"), "7-Zip File Manager");
        assert_eq!(found("7-zip"), "7-Zip File Manager");
        assert_eq!(found("ideamaker"), "ideaMaker 5.6.0");
        assert_eq!(found("zoom"), "Zoom Workplace");
        assert_eq!(found("edge"), "Microsoft Edge");
        assert_eq!(found("media player"), "Media Player");
        assert_eq!(found("portal 2"), "Portal 2");
        assert_eq!(found("sticky notes"), "Sticky Notes");
        assert_eq!(found("calc"), "Calculator");
        assert_eq!(found("term"), "Terminal");
        assert_eq!(found("Git GUI"), "Git GUI");
        // Same app twice (x86 twin) is not a question: the plain one wins.
        assert_eq!(found("windows powershell"), "Windows PowerShell");
    }

    #[test]
    fn unknown_and_ambiguous_names_do_not_open_a_guess() {
        assert_eq!(best_match("photoshop", &fixture(), WEAK_MATCH), Lookup::None);
        assert_eq!(best_match("word", &fixture(), WEAK_MATCH), Lookup::None);
        assert_eq!(best_match("first link", &fixture(), WEAK_MATCH), Lookup::None);
        assert_eq!(best_match("file menu", &fixture(), WEAK_MATCH), Lookup::None);
        assert!(matches!(
            best_match("git", &fixture(), WEAK_MATCH),
            Lookup::Ambiguous(n) if n.len() == 3
        ));
        // A weak (prefix) match is not enough when the caller asks for a confident one.
        assert_eq!(best_match("calc", &fixture(), STRONG_MATCH), Lookup::None);
        assert!(matches!(best_match("kicad", &fixture(), STRONG_MATCH), Lookup::Found(_)));
    }

    #[test]
    fn an_old_list_answers_at_once_and_is_refreshed_behind() {
        let old = LIST_TTL + Duration::from_secs(1);
        assert_eq!(cache_use(Some(Duration::from_secs(5)), false), Use::Fresh);
        assert_eq!(cache_use(Some(Duration::from_secs(5)), true), Use::Fresh);
        assert_eq!(cache_use(Some(old), false), Use::StaleRefresh);
        assert_eq!(cache_use(Some(old), true), Use::Stale);
        assert_eq!(cache_use(None, false), Use::Cold);
        assert_eq!(cache_use(None, true), Use::Cold);
    }

    #[test]
    fn start_menu_docs_and_uninstallers_are_not_apps() {
        assert!(is_launchable_entry("Notepad", "Microsoft.WindowsNotepad_8wekyb3d8bbwe!App"));
        assert!(is_launchable_entry("Portal 2", "steam://rungameid/620"));
        assert!(!is_launchable_entry("Uninstall Zoom Workplace", "Microsoft.AutoGenerated.{A6C9}"));
        assert!(!is_launchable_entry("7-Zip Help", r"{6D80}\7-Zip\7-zip.chm"));
        assert!(!is_launchable_entry("Node.js website", "https://nodejs.org/"));
        assert!(!is_launchable_entry("Git Release Notes", r"{6D80}\Git\ReleaseNotes.html"));
    }
}

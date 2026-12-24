//! One run of the program under test: started on the hidden desktop this process is on, in a job
//! that ends it with the hunt, with folders of its own for its settings.

use crate::capture::Rect;
use crate::ground;
use crate::privacy::pid_of;
use std::collections::HashSet;
use std::io::Read;
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{CloseHandle, HANDLE, HWND, LPARAM, WPARAM};
use windows::Win32::System::JobObjects::*;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::BOOL;

pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// A job that ends what is in it when the hunt does, however the hunt ends.
pub struct Job(HANDLE);

impl Job {
    /// `walls`: what is in it can't read or write the clipboard (it is the user's, whatever the
    /// desktop), sign the user out, or change Windows' display and system settings.
    pub fn new(walls: bool) -> Option<Self> {
        unsafe {
            let job = Self(CreateJobObjectW(None, None).ok()?);
            let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(job.0, JobObjectExtendedLimitInformation, (&raw const info).cast(), size_of_val(&info) as u32).ok()?;
            if walls {
                let ui = JOBOBJECT_BASIC_UI_RESTRICTIONS {
                    UIRestrictionsClass: JOB_OBJECT_UILIMIT_READCLIPBOARD
                        | JOB_OBJECT_UILIMIT_WRITECLIPBOARD
                        | JOB_OBJECT_UILIMIT_EXITWINDOWS
                        | JOB_OBJECT_UILIMIT_DISPLAYSETTINGS
                        | JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS
                        | JOB_OBJECT_UILIMIT_DESKTOP,
                };
                SetInformationJobObject(job.0, JobObjectBasicUIRestrictions, (&raw const ui).cast(), size_of_val(&ui) as u32).ok()?;
            }
            Some(job)
        }
    }

    pub fn hold(&self, child: &Child) -> bool {
        unsafe { AssignProcessToJobObject(self.0, HANDLE(child.as_raw_handle())) }.is_ok()
    }

    pub fn pids(&self) -> Vec<u32> {
        #[repr(C)]
        struct List {
            assigned: u32,
            listed: u32,
            ids: [usize; 256],
        }
        let mut l = List { assigned: 0, listed: 0, ids: [0; 256] };
        let got = unsafe { QueryInformationJobObject(Some(self.0), JobObjectBasicProcessIdList, (&raw mut l).cast(), size_of::<List>() as u32, None) };
        if got.is_err() {
            return Vec::new();
        }
        l.ids[..(l.listed as usize).min(256)].iter().map(|&p| p as u32).collect()
    }

    pub fn end(&self) {
        let _ = unsafe { TerminateJobObject(self.0, 0xC0DE) };
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        let _ = unsafe { CloseHandle(self.0) };
    }
}

/// Runs a program to its end with no window, for `most` at the longest: its exit code (`None`:
/// it took too long and was ended) and what it wrote.
pub fn run_hidden(line: &[String], cwd: &Path, input: Option<&str>, most: Duration) -> Result<(Option<i32>, String), String> {
    let (program, args) = line.split_first().ok_or("an empty command")?;
    let mut cmd = Command::new(program);
    cmd.args(args).current_dir(cwd).creation_flags(CREATE_NO_WINDOW).stdout(Stdio::piped()).stderr(Stdio::piped());
    cmd.stdin(if input.is_some() { Stdio::piped() } else { Stdio::null() });
    // An agent's own marks on the environment would reach the program it is asked to run.
    for (k, _) in std::env::vars_os() {
        let name = k.to_string_lossy().to_uppercase();
        if name.starts_with("CLAUDECODE") || name.starts_with("CLAUDE_CODE") {
            cmd.env_remove(&k);
        }
    }
    let mut child = cmd.spawn().map_err(|e| format!("{program} did not start: {e}"))?;
    let job = Job::new(false);
    if let Some(j) = &job {
        j.hold(&child);
    }
    if let (Some(text), Some(mut pipe)) = (input.map(str::to_string), child.stdin.take()) {
        std::thread::spawn(move || {
            let _ = std::io::Write::write_all(&mut pipe, text.as_bytes());
        });
    }
    fn drain(pipe: Option<impl Read + Send + 'static>) -> std::thread::JoinHandle<Vec<u8>> {
        std::thread::spawn(move || {
            let mut all = Vec::new();
            if let Some(mut p) = pipe {
                let _ = p.read_to_end(&mut all);
            }
            all
        })
    }
    let (out, err) = (drain(child.stdout.take()), drain(child.stderr.take()));
    let end = Instant::now() + most;
    let code = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status.code().unwrap_or(-1)),
            Ok(None) if Instant::now() < end => std::thread::sleep(Duration::from_millis(50)),
            _ => {
                if let Some(j) = &job {
                    j.end();
                }
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let mut all = out.join().unwrap_or_default();
    all.extend(err.join().unwrap_or_default());
    Ok((code, String::from_utf8_lossy(&all).into_owned()))
}

/// A window of the program under test.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Win {
    pub hwnd: isize,
    pub pid: u32,
    pub title: String,
    pub class: String,
    pub rect: Rect,
    /// Takes input: a window under a dialog does not.
    pub enabled: bool,
    /// Belongs to another window (a dialog).
    pub owned: bool,
    /// Has a title bar. A menu or a tooltip has none.
    pub captioned: bool,
}

/// The browser Windows lends a program to draw its own window with: part of the program.
fn draws_it(process: &str) -> bool {
    process.eq_ignore_ascii_case("msedgewebview2.exe")
}

/// What starts it.
#[derive(Clone, Debug, Default)]
pub struct Launch {
    pub exe: PathBuf,
    pub args: Vec<String>,
    pub cwd: PathBuf,
    pub env: Vec<(String, String)>,
    /// Its settings, temporary files and saved files go in here.
    pub data: PathBuf,
    /// It draws with a web view, whose pages have a sandbox that does not start behind walls.
    pub web_view: bool,
}

/// How it ended when nobody asked it to.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Crash {
    pub code: i32,
    /// What it wrote, and what Windows noted about it.
    pub trace: String,
}

pub struct App {
    child: Child,
    job: Job,
    /// The walls of [`Job::new`] stand.
    pub walled: bool,
    pub launch: Launch,
    written: PathBuf,
}

/// The folders a program finds through its environment, all inside `data`.
fn own_folders(data: &Path) -> Vec<(&'static str, PathBuf)> {
    let home = data.join("home");
    vec![
        ("APPDATA", data.join("roaming")),
        ("LOCALAPPDATA", data.join("local")),
        ("TEMP", data.join("temp")),
        ("TMP", data.join("temp")),
        ("USERPROFILE", home.clone()),
        ("HOME", home),
    ]
}

impl App {
    pub fn start(launch: &Launch) -> Result<Self, String> {
        let data = &launch.data;
        for (_, dir) in own_folders(data) {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        for dir in ["home/Documents", "home/Desktop", "files"] {
            std::fs::create_dir_all(data.join(dir)).map_err(|e| e.to_string())?;
        }
        let written = data.join("written.txt");
        let out = std::fs::File::create(&written).map_err(|e| e.to_string())?;
        let err = out.try_clone().map_err(|e| e.to_string())?;
        let make = |walls: bool| -> Result<(Child, Job, bool), String> {
            let mut cmd = Command::new(&launch.exe);
            cmd.args(&launch.args).current_dir(&launch.cwd).creation_flags(CREATE_NO_WINDOW);
            cmd.envs(own_folders(data)).envs(launch.env.iter().map(|(k, v)| (k, v)));
            cmd.stdin(Stdio::null());
            cmd.stdout(out.try_clone().map_err(|e| e.to_string())?).stderr(err.try_clone().map_err(|e| e.to_string())?);
            let job = Job::new(walls).ok_or("no job for the program")?;
            let mut child = cmd.spawn().map_err(|e| format!("{} did not start: {e}", launch.exe.display()))?;
            let held = job.hold(&child);
            if !held {
                let _ = child.kill();
                let _ = child.wait();
            }
            Ok((child, job, held))
        };
        let (child, job, walled) = match make(!launch.web_view)? {
            (child, job, true) if launch.web_view => (child, job, false),
            (child, job, true) => (child, job, true),
            // Windows allows no walls inside the job of whoever started the hunt.
            _ => {
                let (child, job, held) = make(false)?;
                if !held {
                    return Err("the program could not be held in a job".into());
                }
                (child, job, false)
            }
        };
        Ok(Self { child, job, walled, launch: launch.clone(), written })
    }

    /// The program and what it started.
    pub fn pids(&self) -> Vec<u32> {
        self.job.pids()
    }

    /// Ended: its exit code, once nothing of it runs any more (or its first process failed).
    pub fn ended(&mut self) -> Option<i32> {
        let code = self.child.try_wait().ok()??.code().unwrap_or(-1);
        (code != 0 || self.pids().is_empty()).then_some(code)
    }

    /// Its visible windows, front to back.
    pub fn windows(&self) -> Vec<Win> {
        let pids: HashSet<u32> = self.pids().into_iter().collect();
        unsafe extern "system" fn visit(h: HWND, lp: LPARAM) -> BOOL {
            unsafe { &mut *(lp.0 as *mut Vec<HWND>) }.push(h);
            BOOL(1)
        }
        let mut all: Vec<HWND> = Vec::new();
        unsafe {
            let _ = EnumWindows(Some(visit), LPARAM((&raw mut all) as isize));
        }
        all.into_iter()
            .filter(|&h| unsafe { IsWindowVisible(h) }.as_bool() && pids.contains(&pid_of(h)))
            .filter_map(|h| {
                let w = ground::window_info(h.0 as isize, &[])?;
                let style = unsafe { GetWindowLongW(h, GWL_STYLE) } as u32;
                let minimized = unsafe { IsIconic(h) }.as_bool();
                (minimized || (w.rect.w() > 8 && w.rect.h() > 8)).then(|| Win {
                    hwnd: w.hwnd,
                    pid: w.pid,
                    title: w.title,
                    class: w.class,
                    rect: w.rect,
                    enabled: unsafe { windows::Win32::UI::Input::KeyboardAndMouse::IsWindowEnabled(h) }.as_bool(),
                    owned: unsafe { GetWindow(h, GW_OWNER) }.is_ok_and(|o| !o.0.is_null()),
                    captioned: style & WS_CAPTION.0 == WS_CAPTION.0,
                })
            })
            .collect()
    }

    /// It runs a web view.
    pub fn draws_with_web_view(&self) -> bool {
        self.pids().into_iter().filter_map(process_name).any(|n| draws_it(&n))
    }

    /// Processes it started that are not itself: a browser, a tool. Their names.
    pub fn others(&self) -> Vec<(u32, String)> {
        let own = self.launch.exe.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
        self.pids()
            .into_iter()
            .filter_map(|p| Some((p, process_name(p)?)))
            .filter(|(p, n)| *p != self.child.id() && n.to_lowercase() != own && !draws_it(n))
            .collect()
    }

    /// Asks its windows to close, as their X does, and waits. Whether all of it ended.
    pub fn close(&mut self, most: Duration) -> bool {
        for w in self.windows().iter().filter(|w| w.enabled) {
            let _ = unsafe { PostMessageW(Some(HWND(w.hwnd as *mut _)), WM_CLOSE, WPARAM(0), LPARAM(0)) };
        }
        let end = Instant::now() + most;
        while !self.pids().is_empty() {
            if Instant::now() >= end {
                return false;
            }
            std::thread::sleep(Duration::from_millis(60));
        }
        true
    }

    pub fn kill(&mut self) {
        self.job.end();
        let _ = self.child.wait();
    }

    /// What it wrote, and what Windows noted of a crash in the last minutes.
    pub fn crash(&self, code: i32) -> Crash {
        let mut trace = std::fs::read(&self.written).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
        let exe = self.launch.exe.file_name().unwrap_or_default().to_string_lossy().into_owned();
        // The .NET runtime and Windows write the reason a moment after the program is gone.
        for _ in 0..4 {
            std::thread::sleep(Duration::from_millis(700));
            let line: Vec<String> = [
                "wevtutil.exe",
                "qe",
                "Application",
                "/q:*[System[Provider[@Name='.NET Runtime' or @Name='Application Error' or @Name='Python'] and TimeCreated[timediff(@SystemTime) <= 60000]]]",
                "/f:text",
                "/rd:true",
                "/c:3",
            ]
            .map(String::from)
            .to_vec();
            let Ok((_, noted)) = run_hidden(&line, Path::new("."), None, Duration::from_secs(20)) else { break };
            if noted.contains(&exe) {
                trace.push_str(&noted);
                break;
            }
        }
        Crash { code, trace: trace.trim().chars().take(6_000).collect() }
    }
}

impl Drop for App {
    fn drop(&mut self) {
        self.kill();
    }
}

fn process_name(pid: u32) -> Option<String> {
    use windows::Win32::System::Threading::{OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW};
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
        let mut buf = [0u16; 600];
        let mut n = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(h, PROCESS_NAME_WIN32, windows::core::PWSTR(buf.as_mut_ptr()), &mut n).is_ok();
        let _ = CloseHandle(h);
        ok.then(|| String::from_utf16_lossy(&buf[..n as usize]).rsplit('\\').next().unwrap_or_default().to_string())
    }
}

/// The window answers a message that asks nothing of it, within `most`.
pub fn answers(hwnd: isize, most: Duration) -> bool {
    let end = Instant::now() + most;
    loop {
        let t = Instant::now();
        if ground::ask_window(HWND(hwnd as *mut _), WM_NULL, 0, 0).is_some() || !unsafe { IsWindow(Some(HWND(hwnd as *mut _))) }.as_bool() {
            return true;
        }
        if Instant::now() >= end {
            return false;
        }
        // Windows gives up on a hung window at once: the wait is this one's to do.
        std::thread::sleep(Duration::from_millis(300).saturating_sub(t.elapsed()));
    }
}

/// Runs this program again, on a desktop of its own that nobody sees, and waits for its end.
/// Everything it starts opens there too.
pub fn on_hidden_desktop(args: &[String]) -> Result<u32, String> {
    use windows::Win32::Foundation::{HANDLE_FLAG_INHERIT, SetHandleInformation};
    use windows::Win32::System::StationsAndDesktops::{CloseDesktop, CreateDesktopW, DESKTOP_CONTROL_FLAGS};
    use windows::Win32::System::Threading::*;
    use windows::core::{PCWSTR, PWSTR};
    let wide = |s: &str| s.encode_utf16().chain(Some(0)).collect::<Vec<u16>>();
    let desk = wide(&format!("clappy-hunt-{}", std::process::id()));
    let mut place = wide(&format!("winsta0\\clappy-hunt-{}", std::process::id()));
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut line = quoted(&exe.to_string_lossy());
    for a in args {
        line.push(' ');
        line.push_str(&quoted(a));
    }
    let mut line = wide(&line);
    unsafe {
        let h = CreateDesktopW(PCWSTR(desk.as_ptr()), PCWSTR::null(), None, DESKTOP_CONTROL_FLAGS(0), 0x1000_0000, None)
            .map_err(|e| format!("no hidden desktop: {}", e.message()))?;
        let std_handles = [std::io::stdin().as_raw_handle(), std::io::stdout().as_raw_handle(), std::io::stderr().as_raw_handle()].map(HANDLE);
        for s in std_handles {
            let _ = SetHandleInformation(s, HANDLE_FLAG_INHERIT.0, HANDLE_FLAG_INHERIT);
        }
        let start = STARTUPINFOW {
            cb: size_of::<STARTUPINFOW>() as u32,
            lpDesktop: PWSTR(place.as_mut_ptr()),
            dwFlags: STARTF_USESTDHANDLES,
            hStdInput: std_handles[0],
            hStdOutput: std_handles[1],
            hStdError: std_handles[2],
            ..Default::default()
        };
        std::env::set_var(PARENT, std::process::id().to_string());
        let mut made = PROCESS_INFORMATION::default();
        let started = CreateProcessW(None, Some(PWSTR(line.as_mut_ptr())), None, None, true, PROCESS_CREATION_FLAGS(CREATE_NO_WINDOW.0), None, None, &start, &mut made);
        let done = started.map_err(|e| format!("could not start on the hidden desktop: {}", e.message())).map(|()| {
            WaitForSingleObject(made.hProcess, INFINITE);
            let mut code = 1;
            let _ = GetExitCodeProcess(made.hProcess, &mut code);
            let _ = CloseHandle(made.hThread);
            let _ = CloseHandle(made.hProcess);
            code
        });
        let _ = CloseDesktop(h);
        done
    }
}

/// Set for the one on the hidden desktop: the process that waits for it.
pub const PARENT: &str = "CLIPPY_CLAPPY_HUNT_PARENT";

/// The process whose id is in this file runs. No hunt waits longer than half an hour.
pub fn runs(file: &Path) -> bool {
    use windows::Win32::Foundation::WAIT_TIMEOUT;
    use windows::Win32::System::Threading::{OpenProcess, PROCESS_SYNCHRONIZE, WaitForSingleObject};
    let old = std::fs::metadata(file).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|t| t > Duration::from_secs(1_800));
    let Some(pid) = std::fs::read_to_string(file).ok().filter(|_| !old).and_then(|p| p.trim().parse().ok()) else { return false };
    unsafe {
        let Ok(h) = OpenProcess(PROCESS_SYNCHRONIZE, false, pid) else { return false };
        let runs = WaitForSingleObject(h, 0) == WAIT_TIMEOUT;
        let _ = CloseHandle(h);
        runs
    }
}

/// The process that waits for this one is gone (Ctrl+C, its terminal closed).
pub fn left_alone() -> bool {
    use windows::Win32::Foundation::WAIT_TIMEOUT;
    use windows::Win32::System::Threading::{OpenProcess, PROCESS_SYNCHRONIZE, WaitForSingleObject};
    let Some(pid) = std::env::var(PARENT).ok().and_then(|p| p.parse().ok()) else { return true };
    unsafe {
        let Ok(h) = OpenProcess(PROCESS_SYNCHRONIZE, false, pid) else { return true };
        let runs = WaitForSingleObject(h, 0) == WAIT_TIMEOUT;
        let _ = CloseHandle(h);
        !runs
    }
}

/// One argument of a command line, as Windows programs read it back.
fn quoted(arg: &str) -> String {
    if !arg.is_empty() && !arg.contains([' ', '\t', '"']) {
        return arg.to_string();
    }
    let mut out = String::from("\"");
    let mut slashes = 0;
    for c in arg.chars() {
        match c {
            '\\' => slashes += 1,
            '"' => {
                out.push_str(&"\\".repeat(slashes * 2 + 1));
                slashes = 0;
            }
            _ => {
                out.push_str(&"\\".repeat(slashes));
                slashes = 0;
            }
        }
        if c != '\\' {
            out.push(c);
        }
    }
    out.push_str(&"\\".repeat(slashes * 2));
    out.push('"');
    out
}

/// No box from Windows about a program that crashed: the hunt sees it by itself.
pub fn no_crash_boxes() {
    use windows::Win32::System::Diagnostics::Debug::{SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX, SetErrorMode};
    unsafe { SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_argument_survives_the_command_line() {
        assert_eq!(quoted("plain"), "plain");
        assert_eq!(quoted(r"C:\a b\"), r#""C:\a b\\""#);
        assert_eq!(quoted(r#"say "hi""#), r#""say \"hi\"""#);
        assert_eq!(quoted(""), "\"\"");
    }

    #[test]
    fn a_web_view_is_part_of_the_program_and_a_browser_is_not() {
        assert!(draws_it("msedgewebview2.exe") && draws_it("MSEdgeWebView2.exe"));
        assert!(!draws_it("msedge.exe") && !draws_it("explorer.exe"));
    }

    #[test]
    fn every_folder_it_finds_by_name_is_the_tests_own() {
        let data = Path::new(r"C:\hunt\data");
        let all = own_folders(data);
        assert!(all.iter().all(|(_, p)| p.starts_with(data)));
        for name in ["APPDATA", "LOCALAPPDATA", "TEMP", "USERPROFILE"] {
            assert!(all.iter().any(|(k, _)| *k == name), "{name}");
        }
    }

    #[test]
    fn a_command_that_never_ends_is_ended() {
        let t = Instant::now();
        let line = ["ping.exe", "-n", "30", "127.0.0.1"].map(String::from);
        let (code, _) = run_hidden(&line, Path::new("."), None, Duration::from_millis(300)).unwrap();
        assert!(code.is_none() && t.elapsed() < Duration::from_secs(5));
    }
}

//! Managed local Vulkan `llama-server` launcher (zero flashing console windows, AMD Radeon /
//! Intel / NVIDIA Vulkan GPU offload, Flash Attention, prompt KV-cache reuse).
//!
//! Where it runs is decided at each start ([`choose_placement`]): on ONE card, the one the screen
//! is on, when the model fits in that card's free memory; otherwise on the CPU. Never split over
//! two cards, never spilled past a card.

use crate::transport::HttpClient;
use std::net::{SocketAddr, TcpStream};
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
    SetInformationJobObject,
};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
/// The server's priority on a card. There its CPU work is one thread feeding the card, and a
/// busy CPU starves it at normal priority: measured with GUI-Owl-1.5-4B Q4_K_M on an RX 7900 XT
/// while compilers held the CPU at 100%, 9-17 tok/s at normal and 168 tok/s above normal.
const ABOVE_NORMAL_PRIORITY_CLASS: u32 = 0x0000_8000;
pub const DEFAULT_LOCAL_PORT: u16 = 8080;

/// Clears the inherit flag on this program's standard handles, so a server started after it
/// does not hold them: a caller that reads `--server-start`'s output through a pipe otherwise
/// waits until the server ends. For the detached start only, where this program ends next.
pub fn keep_std_handles_from_children() {
    use std::os::windows::io::AsRawHandle;
    use windows::Win32::Foundation::{HANDLE_FLAG_INHERIT, HANDLE_FLAGS, SetHandleInformation};
    let handles = [
        std::io::stdin().as_raw_handle(),
        std::io::stdout().as_raw_handle(),
        std::io::stderr().as_raw_handle(),
    ];
    for h in handles {
        if !h.is_null() {
            // SAFETY: a handle this process owns; a failure leaves it as it was
            unsafe {
                let _ = SetHandleInformation(HANDLE(h), HANDLE_FLAG_INHERIT.0, HANDLE_FLAGS(0));
            }
        }
    }
}

/// How the server process is created: no window; above normal priority on a card only (on the
/// CPU it computes on every thread, and stays at normal so it takes nothing from the PC's work).
fn server_creation_flags(on_card: bool) -> u32 {
    if on_card { CREATE_NO_WINDOW | ABOVE_NORMAL_PRIORITY_CLASS } else { CREATE_NO_WINDOW }
}

#[derive(Clone, Debug)]
pub struct LocalModelAssets {
    pub server_exe: PathBuf,
    pub model_gguf: PathBuf,
    pub mmproj_gguf: Option<PathBuf>,
    pub model_name: String,
}

fn app_data_root() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA").map(|p| PathBuf::from(p).join("ClippyClappy"))
}

/// What a prompt that needs the model is answered with when no model can be reached.
pub const NO_MODEL: &str = "No local model";

/// The installed `llama-server.exe`, when it is there.
pub fn installed_server_exe() -> Option<PathBuf> {
    let exe = app_data_root()?.join("llama").join("llama-server.exe");
    exe.is_file().then_some(exe)
}

/// What the local engine still lacks, in one line (`--doctor`, `--server-start`).
pub fn install_gap() -> String {
    let Some(root) = app_data_root() else {
        return "no %LOCALAPPDATA% folder".into();
    };
    if installed_server_exe().is_none() {
        return format!("no llama-server.exe in {}", root.join("llama").display());
    }
    format!("no model: put a .gguf (and its mmproj) in {}", root.join("models").display())
}

/// Locate installed `llama-server.exe` strictly under `%LOCALAPPDATA%\ClippyClappy\llama\`
/// (never falls back to untrusted CWD!) and the best local GGUF + `mmproj` pair on disk.
pub fn find_installed_assets() -> Option<LocalModelAssets> {
    let root = app_data_root()?;
    let server_exe = root.join("llama").join("llama-server.exe");
    if !server_exe.is_file() {
        return None;
    }

    let model_dir = root.join("models");
    let entries: Vec<PathBuf> = std::fs::read_dir(&model_dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        })
        .collect();

    let mut models: Vec<PathBuf> = entries
        .iter()
        .filter(|p| {
            let n = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            !n.contains("mmproj") && !n.contains("imatrix")
        })
        .cloned()
        .collect();
    if models.is_empty() {
        return None;
    }

    // Prioritize GUI-Owl-1.5 / Fara1.5 / MAI-UI / Holo2 / Qwen3-VL first, then i1-Q4_K_M / Q4_K_M.
    models.sort_by_key(|p| {
        let n = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let fam = if n.contains("gui-owl-1.5") {
            0
        } else if n.contains("fara1.5") || n.contains("fara-1.5") {
            1
        } else if n.contains("mai-ui") {
            2
        } else if n.contains("holo2") {
            3
        } else if n.contains("qwen3") {
            4
        } else {
            9
        };
        let quant = if n.contains("i1-q4_k_m") {
            0
        } else if n.contains("q4_k_m") {
            1
        } else if n.contains("q5_k_m") {
            2
        } else {
            5
        };
        (fam, quant, n)
    });

    let model_gguf = models.remove(0);
    let model_name = model_gguf
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("local-vlm")
        .to_string();

    // Prefer full f16 mmproj over Q8_0 for crisp UI coordinate grounding.
    let mut mmprojs: Vec<PathBuf> = entries
        .into_iter()
        .filter(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.to_ascii_lowercase().contains("mmproj"))
        })
        .collect();
    mmprojs.sort_by_key(|p| {
        let n = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if n.contains("f16") { 0 } else { 1 }
    });
    let mmproj_gguf = mmprojs.into_iter().next();

    Some(LocalModelAssets {
        server_exe,
        model_gguf,
        mmproj_gguf,
        model_name,
    })
}

/// Card memory the model needs beyond its files: the context's cache, the compute buffers and a
/// margin. Past the card's memory Windows spills into shared memory, which is slower than the CPU
/// and slows whatever else is on the card.
pub const CARD_HEADROOM_MIB: u64 = 1024;
/// Names where the server must run: `cpu`, a device id (`Vulkan1`) or part of a card's name.
pub const DEVICE_ENV: &str = "CLIPPY_CLAPPY_DEVICE";
/// `--list-devices` is given this long.
const LIST_WAIT: Duration = Duration::from_secs(8);

/// One graphics device as `llama-server --list-devices` prints it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuDevice {
    /// `Vulkan0`
    pub id: String,
    pub name: String,
    pub total_mib: u64,
    pub free_mib: u64,
}

/// Where the model runs: on ONE card (never split over two), or on the CPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Placement {
    Card(GpuDevice),
    Cpu { why: String },
}

impl Placement {
    /// `Vulkan0` or `cpu`.
    pub fn device(&self) -> &str {
        match self {
            Placement::Card(d) => &d.id,
            Placement::Cpu { .. } => "cpu",
        }
    }

    /// One line for `--doctor` and `--server-start`.
    pub fn words(&self) -> String {
        match self {
            Placement::Card(d) => format!("{} ({}, {} MiB free)", d.name, d.id, d.free_mib),
            Placement::Cpu { why } => format!("the CPU ({why})"),
        }
    }
}

/// The devices in `--list-devices` output: `  Vulkan0: AMD Radeon RX 7900 XT (20464 MiB, 3677 MiB free)`.
pub fn parse_devices(text: &str) -> Vec<GpuDevice> {
    text.lines()
        .filter_map(|line| {
            let (id, rest) = line.trim().split_once(": ")?;
            let is_id = !id.is_empty()
                && id.chars().all(|c| c.is_ascii_alphanumeric())
                && id.ends_with(|c: char| c.is_ascii_digit());
            if !is_id {
                return None;
            }
            let (name, mem) = rest.rsplit_once(" (")?;
            let (total, free) = mem.strip_suffix(')')?.split_once(',')?;
            let mib = |s: &str| s.split_whitespace().next()?.parse::<u64>().ok();
            Some(GpuDevice {
                id: id.to_string(),
                name: name.trim().to_string(),
                total_mib: mib(total)?,
                free_mib: mib(free)?,
            })
        })
        .collect()
}

/// The graphics devices this `llama-server` can use (none when it lists none or can't be run).
pub fn list_devices(server_exe: &Path) -> Vec<GpuDevice> {
    use std::io::Read;
    let Ok(mut child) = Command::new(server_exe)
        .arg("--list-devices")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
    else {
        return Vec::new();
    };
    let Some(mut out) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return Vec::new();
    };
    let reader = std::thread::spawn(move || {
        let mut text = String::new();
        let _ = out.read_to_string(&mut text);
        text
    });
    let deadline = Instant::now() + LIST_WAIT;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(15)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break;
            }
        }
    }
    parse_devices(&reader.join().unwrap_or_default())
}

/// The name of the card the primary screen is on (`AMD Radeon RX 7900 XT`).
pub fn display_adapter() -> Option<String> {
    use windows::Win32::Graphics::Gdi::{
        DISPLAY_DEVICE_PRIMARY_DEVICE, DISPLAY_DEVICEW, EnumDisplayDevicesW,
    };
    use windows::core::PCWSTR;
    for i in 0..64 {
        let mut dd = DISPLAY_DEVICEW {
            cb: size_of::<DISPLAY_DEVICEW>() as u32,
            ..Default::default()
        };
        // SAFETY: `dd` is a DISPLAY_DEVICEW of the size it states; no device name = the adapters.
        if !unsafe { EnumDisplayDevicesW(PCWSTR::null(), i, &mut dd, 0) }.as_bool() {
            return None;
        }
        if dd.StateFlags.contains(DISPLAY_DEVICE_PRIMARY_DEVICE) {
            let len = dd
                .DeviceString
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(dd.DeviceString.len());
            let name = String::from_utf16_lossy(&dd.DeviceString[..len]);
            return (!name.trim().is_empty()).then(|| name.trim().to_string());
        }
    }
    None
}

fn plain_name(name: &str) -> String {
    name.to_ascii_lowercase()
        .replace("(tm)", " ")
        .replace("(r)", " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn same_card(a: &str, b: &str) -> bool {
    let (a, b) = (plain_name(a), plain_name(b));
    !a.is_empty() && !b.is_empty() && (a == b || a.contains(&b) || b.contains(&a))
}

/// Card memory the model takes: its files plus [`CARD_HEADROOM_MIB`].
pub fn need_mib(assets: &LocalModelAssets) -> u64 {
    let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    let files = size(&assets.model_gguf) + assets.mmproj_gguf.as_deref().map(size).unwrap_or(0);
    files.div_ceil(1024 * 1024) + CARD_HEADROOM_MIB
}

/// Where the model runs. `want` is [`DEVICE_ENV`]'s value; `display` the screen's card.
///
/// With nothing asked: the card the screen is on (a second card may be one another program
/// switches off, and a model split over two cards dies with either), and only when the model fits
/// in what is free there now. Otherwise the CPU: slower, but it takes nothing from a model or a
/// game already on the card.
pub fn choose_placement(
    devices: &[GpuDevice],
    display: Option<&str>,
    want: Option<&str>,
    need_mib: u64,
) -> Placement {
    let want = want.map(str::trim).filter(|w| !w.is_empty());
    if let Some(w) = want
        && (w.eq_ignore_ascii_case("cpu") || w.eq_ignore_ascii_case("none"))
    {
        return Placement::Cpu {
            why: format!("{DEVICE_ENV}={w}"),
        };
    }
    if devices.is_empty() {
        return Placement::Cpu {
            why: "llama-server lists no graphics card".into(),
        };
    }
    let picked = match want {
        Some(w) => {
            let Some(d) = devices.iter().find(|d| {
                d.id.eq_ignore_ascii_case(w) || plain_name(&d.name).contains(&plain_name(w))
            }) else {
                return Placement::Cpu {
                    why: format!("{DEVICE_ENV}={w} is not a card llama-server lists"),
                };
            };
            d
        }
        None => display
            .and_then(|name| devices.iter().find(|d| same_card(&d.name, name)))
            .or_else(|| devices.iter().max_by_key(|d| d.total_mib))
            .unwrap_or(&devices[0]),
    };
    if picked.free_mib >= need_mib {
        Placement::Card(picked.clone())
    } else {
        Placement::Cpu {
            why: format!(
                "{} has {} MiB free, the model needs {need_mib}",
                picked.name, picked.free_mib
            ),
        }
    }
}

/// Where the installed model would run right now on this PC.
pub fn placement_now(assets: &LocalModelAssets) -> Placement {
    let want = std::env::var(DEVICE_ENV).ok();
    let cpu_asked = want
        .as_deref()
        .map(str::trim)
        .is_some_and(|w| w.eq_ignore_ascii_case("cpu") || w.eq_ignore_ascii_case("none"));
    let devices = if cpu_asked {
        Vec::new()
    } else {
        list_devices(&assets.server_exe)
    };
    choose_placement(
        &devices,
        display_adapter().as_deref(),
        want.as_deref(),
        need_mib(assets),
    )
}

/// What the detached server was started as: `%LOCALAPPDATA%\ClippyClappy\llama\server.json`.
fn state_path() -> Option<PathBuf> {
    app_data_root().map(|r| r.join("llama").join("server.json"))
}

fn write_state(placement: &Placement, model: &str, pid: u32) {
    let Some(path) = state_path() else { return };
    let (name, why) = match placement {
        Placement::Card(d) => (d.name.as_str(), ""),
        Placement::Cpu { why } => ("CPU", why.as_str()),
    };
    let v = serde_json::json!({
        "pid": pid,
        "device": placement.device(),
        "name": name,
        "why": why,
        "model": model,
    });
    let _ = std::fs::write(path, v.to_string());
}

/// (device, name, why) of the running detached server, as it was started.
pub fn running_state() -> Option<(String, String, String)> {
    let text = std::fs::read_to_string(state_path()?).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let s = |k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
    Some((s("device"), s("name"), s("why")))
}

fn same_file_path(a: &Path, b: &Path) -> bool {
    let norm = |p: &Path| p.to_string_lossy().replace('/', "\\").to_lowercase();
    norm(a) == norm(b)
}

/// Ends the installed model server (`%LOCALAPPDATA%\ClippyClappy\llama\llama-server.exe`), started
/// by any run: how many processes were ended. Only a process whose program is that very file is
/// touched, checked on the handle that ends it: another program's `llama-server.exe` stays.
pub fn stop_installed_server() -> usize {
    use windows::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW,
        TH32CS_SNAPPROCESS,
    };
    use windows::Win32::System::Threading::{
        OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE,
        PROCESS_TERMINATE, QueryFullProcessImageNameW, TerminateProcess, WaitForSingleObject,
    };
    use windows::core::PWSTR;

    let Some(ours) = app_data_root().map(|r| r.join("llama").join("llama-server.exe")) else {
        return 0;
    };
    let mut pids = Vec::new();
    // SAFETY: a process snapshot, walked with an entry of the size it states, closed after.
    unsafe {
        let Ok(snap) = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) else {
            return 0;
        };
        let mut pe = PROCESSENTRY32W {
            dwSize: size_of::<PROCESSENTRY32W>() as u32,
            ..Default::default()
        };
        if Process32FirstW(snap, &mut pe).is_ok() {
            loop {
                let len = pe.szExeFile.iter().position(|&c| c == 0).unwrap_or(pe.szExeFile.len());
                let name = String::from_utf16_lossy(&pe.szExeFile[..len]);
                if name.eq_ignore_ascii_case("llama-server.exe") {
                    pids.push(pe.th32ProcessID);
                }
                if Process32NextW(snap, &mut pe).is_err() {
                    break;
                }
            }
        }
        let _ = CloseHandle(snap);
    }
    let mut ended = 0;
    for pid in pids {
        // SAFETY: the handle is checked to be our server before it ends anything, then closed.
        unsafe {
            let Ok(h) = OpenProcess(
                PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE,
                false,
                pid,
            ) else {
                continue;
            };
            let mut buf = vec![0u16; 1024];
            let mut size = buf.len() as u32;
            let is_ours = QueryFullProcessImageNameW(h, PROCESS_NAME_WIN32, PWSTR(buf.as_mut_ptr()), &mut size)
                .is_ok()
                && same_file_path(Path::new(&String::from_utf16_lossy(&buf[..size as usize])), &ours);
            if is_ours && TerminateProcess(h, 0).is_ok() {
                let _ = WaitForSingleObject(h, 3000);
                ended += 1;
            }
            let _ = CloseHandle(h);
        }
    }
    if let Some(p) = state_path() {
        let _ = std::fs::remove_file(p);
    }
    ended
}

/// True when the server at `port` is answering nobody right now (`/slots`).
pub fn server_idle(port: u16) -> bool {
    let client = HttpClient::new(true);
    let url = format!("http://127.0.0.1:{port}/slots");
    let Ok((200, body)) = client.get(&url, &[], Duration::from_millis(400)) else {
        return false;
    };
    serde_json::from_str::<serde_json::Value>(&body)
        .ok()
        .and_then(|v| v.as_array().cloned())
        .is_some_and(|slots| {
            !slots.is_empty()
                && slots
                    .iter()
                    .all(|s| s.get("is_processing").and_then(|b| b.as_bool()) == Some(false))
        })
}

pub fn health_ok(port: u16) -> bool {
    let client = HttpClient::new(true);
    let url = format!("http://127.0.0.1:{port}/health");
    matches!(client.get(&url, &[], Duration::from_millis(300)), Ok((200, _)))
}

fn port_in_use(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, Duration::from_millis(120)).is_ok()
}

fn create_kill_on_close_job(child: &Child) -> Option<HANDLE> {
    unsafe {
        let job = CreateJobObjectW(None, None).ok()?;
        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
        .is_err()
        {
            let _ = CloseHandle(job);
            return None;
        }
        let proc_h = HANDLE(child.as_raw_handle());
        if AssignProcessToJobObject(job, proc_h).is_err() {
            let _ = CloseHandle(job);
            return None;
        }
        Some(job)
    }
}

/// RAII handle for a managed `llama-server.exe` child process backed by a Win32 Job Object
/// (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` prevents leaked VRAM servers even on Ctrl+C / abort).
pub struct ManagedLlamaServer {
    child: Option<Child>,
    job: Option<HANDLE>,
    pub port: u16,
    pub endpoint: String,
    pub model_name: String,
    /// The one card it runs on, or the CPU.
    pub placement: Placement,
}

impl ManagedLlamaServer {
    pub fn start(assets: &LocalModelAssets, port: u16, ctx_size: u32) -> Result<Self, String> {
        if port_in_use(port) {
            return Err(format!(
                "port 127.0.0.1:{port} is already in use by another process"
            ));
        }
        Self::start_inner(assets, port, ctx_size, true)
    }

    pub fn start_detached(assets: &LocalModelAssets, port: u16, ctx_size: u32) -> Result<Self, String> {
        if port_in_use(port) {
            return Err(format!(
                "port 127.0.0.1:{port} is already in use by another process"
            ));
        }
        Self::start_inner(assets, port, ctx_size, false)
    }

    fn start_inner(
        assets: &LocalModelAssets,
        port: u16,
        ctx_size: u32,
        bind_job: bool,
    ) -> Result<Self, String> {
        let placement = placement_now(assets);
        let on_card = matches!(placement, Placement::Card(_));
        let mut cmd = Command::new(&assets.server_exe);
        let threads = (std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            / 2)
            .clamp(4, 10);
        let batch_threads = (threads + 2).min(12);

        // One card by name, never llama.cpp's default of every card it sees: a model split over
        // two cards ends when either goes (a second card another program switches off).
        cmd.arg("-m")
            .arg(&assets.model_gguf)
            .arg("--device")
            .arg(if on_card { placement.device() } else { "none" })
            .arg("-ngl")
            .arg(if on_card { "99" } else { "0" })
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("--ctx-size")
            .arg(ctx_size.to_string())
            .arg("--batch-size")
            .arg("2048")
            .arg("--ubatch-size")
            .arg("512")
            .arg("-fa")
            .arg("on")
            .arg("-ctk")
            .arg("q8_0")
            .arg("-ctv")
            .arg("q8_0")
            .arg("-cram")
            .arg("2048")
            .arg("-t")
            .arg(threads.to_string())
            .arg("-tb")
            .arg(batch_threads.to_string())
            .arg("--parallel")
            .arg("2")
            .arg("--no-ui")
            // the first command is the warm-up: llama.cpp's own empty run costs 1.6 s of a start
            .arg("--no-warmup")
            .arg("--alias")
            .arg(&assets.model_name);

        if let Some(mm) = &assets.mmproj_gguf {
            cmd.arg("--mmproj")
                .arg(mm)
                .arg(if on_card { "--mmproj-offload" } else { "--no-mmproj-offload" })
                .arg("--image-max-tokens")
                .arg("512");
        }

        // Write server stderr to a log file so startup failures are diagnosable without flashing windows.
        let log_path = assets
            .server_exe
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("llama-server.log");
        let log_file = std::fs::File::create(&log_path).ok();
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(log_file.map(Stdio::from).unwrap_or_else(Stdio::null))
            .creation_flags(server_creation_flags(on_card));

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn llama-server: {e}"))?;
        let job = if bind_job {
            create_kill_on_close_job(&child)
        } else {
            None
        };

        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline {
            if let Ok(Some(status)) = child.try_wait() {
                if let Some(j) = job {
                    unsafe {
                        let _ = CloseHandle(j);
                    }
                }
                let tail = std::fs::read_to_string(&log_path)
                    .unwrap_or_default()
                    .lines()
                    .rev()
                    .take(8)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect::<Vec<_>>()
                    .join("\n");
                return Err(format!(
                    "llama-server exited early ({status}):\n{tail}"
                ));
            }
            if health_ok(port) {
                if !bind_job {
                    write_state(&placement, &assets.model_name, child.id());
                }
                return Ok(Self {
                    child: Some(child),
                    job,
                    port,
                    endpoint: format!("http://127.0.0.1:{port}/v1/chat/completions"),
                    model_name: assets.model_name.clone(),
                    placement,
                });
            }
            std::thread::sleep(Duration::from_millis(120));
        }
        let _ = child.kill();
        let _ = child.wait();
        if let Some(j) = job {
            unsafe {
                let _ = CloseHandle(j);
            }
        }
        Err("timed out waiting for local llama-server /health".into())
    }

    pub fn detach(mut self) {
        self.child = None;
        // Intentionally only safe when spawned via start_detached (job == None).
        if let Some(j) = self.job.take() {
            unsafe {
                let _ = CloseHandle(j);
            }
        }
    }
}

impl Drop for ManagedLlamaServer {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        if let Some(j) = self.job.take() {
            unsafe {
                let _ = CloseHandle(j);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(id: &str, name: &str, total: u64, free: u64) -> GpuDevice {
        GpuDevice {
            id: id.into(),
            name: name.into(),
            total_mib: total,
            free_mib: free,
        }
    }

    #[test]
    fn the_device_list_is_read_as_llama_server_prints_it() {
        let text = "ggml_vulkan: Found 2 Vulkan devices:\nAvailable devices:\n  Vulkan0: AMD Radeon RX 7900 XT (20464 MiB, 3677 MiB free)\n  Vulkan1: Quadro RTX 4000 (8192 MiB, 7900 MiB free)\n";
        assert_eq!(
            parse_devices(text),
            vec![
                card("Vulkan0", "AMD Radeon RX 7900 XT", 20464, 3677),
                card("Vulkan1", "Quadro RTX 4000", 8192, 7900),
            ]
        );
        assert_eq!(
            parse_devices("  Vulkan0: AMD Radeon(TM) 880M Graphics (15837 MiB, 15012 MiB free)"),
            vec![card("Vulkan0", "AMD Radeon(TM) 880M Graphics", 15837, 15012)]
        );
        assert!(parse_devices("Available devices:\n").is_empty());
        assert!(parse_devices("error: could not load (0 MiB, 0 MiB free)").is_empty());
    }

    #[test]
    fn the_model_goes_on_the_screens_card_when_it_fits_there() {
        let both = [
            card("Vulkan0", "Quadro RTX 4000", 8192, 7900),
            card("Vulkan1", "AMD Radeon RX 7900 XT", 20464, 12000),
        ];
        // the screen's card, though the other one is listed first and has room too
        assert_eq!(
            choose_placement(&both, Some("AMD Radeon RX 7900 XT"), None, 4200),
            Placement::Card(both[1].clone())
        );
        // a laptop: one card, the names differ only in marks
        let one = [card("Vulkan0", "AMD Radeon(TM) 880M Graphics", 15837, 15012)];
        assert_eq!(
            choose_placement(&one, Some("AMD Radeon 880M Graphics"), None, 4200),
            Placement::Card(one[0].clone())
        );
        // the screen's card unknown: the biggest card
        assert_eq!(choose_placement(&both, None, None, 4200), Placement::Card(both[1].clone()));
    }

    #[test]
    fn a_full_card_sends_the_model_to_the_cpu_never_to_the_other_card() {
        let both = [
            card("Vulkan0", "AMD Radeon RX 7900 XT", 20464, 3677),
            card("Vulkan1", "Quadro RTX 4000", 8192, 7900),
        ];
        let got = choose_placement(&both, Some("AMD Radeon RX 7900 XT"), None, 4209);
        assert_eq!(
            got,
            Placement::Cpu {
                why: "AMD Radeon RX 7900 XT has 3677 MiB free, the model needs 4209".into()
            }
        );
        assert_eq!(got.device(), "cpu");
        assert!(matches!(choose_placement(&[], Some("x"), None, 1), Placement::Cpu { .. }));
    }

    #[test]
    fn the_owner_can_name_the_card_or_the_cpu() {
        let both = [
            card("Vulkan0", "AMD Radeon RX 7900 XT", 20464, 12000),
            card("Vulkan1", "Quadro RTX 4000", 8192, 7900),
        ];
        let screen = Some("AMD Radeon RX 7900 XT");
        assert!(matches!(choose_placement(&both, screen, Some("cpu"), 4200), Placement::Cpu { .. }));
        assert!(matches!(choose_placement(&both, screen, Some("none"), 4200), Placement::Cpu { .. }));
        assert_eq!(choose_placement(&both, screen, Some("vulkan1"), 4200), Placement::Card(both[1].clone()));
        assert_eq!(choose_placement(&both, screen, Some("quadro"), 4200), Placement::Card(both[1].clone()));
        // a named card that is full, or not there, is still never swapped for another card
        assert!(matches!(choose_placement(&both, screen, Some("quadro"), 8000), Placement::Cpu { .. }));
        assert!(matches!(choose_placement(&both[..1], screen, Some("quadro"), 4200), Placement::Cpu { .. }));
        // an empty value asks nothing
        assert_eq!(choose_placement(&both, screen, Some("  "), 4200), Placement::Card(both[0].clone()));
    }

    #[test]
    fn only_the_installed_servers_own_file_counts_as_ours() {
        let ours = Path::new(r"C:\Users\me\AppData\Local\ClippyClappy\llama\llama-server.exe");
        assert!(same_file_path(Path::new(r"c:\users\ME\appdata\local\clippyclappy\llama\LLAMA-SERVER.EXE"), ours));
        assert!(same_file_path(Path::new("C:/Users/me/AppData/Local/ClippyClappy/llama/llama-server.exe"), ours));
        assert!(!same_file_path(Path::new(r"C:\Users\me\other-app\bin\llama-b13494-vulkan\llama-server.exe"), ours));
    }

    #[test]
    fn the_server_is_above_normal_on_a_card_and_normal_on_the_cpu() {
        assert_eq!(server_creation_flags(true), CREATE_NO_WINDOW | ABOVE_NORMAL_PRIORITY_CLASS);
        assert_eq!(server_creation_flags(false), CREATE_NO_WINDOW);
    }
}

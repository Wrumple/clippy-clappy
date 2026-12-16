//! Managed local Vulkan `llama-server` launcher (zero flashing console windows, AMD Radeon /
//! Intel / NVIDIA Vulkan GPU offload, Flash Attention, prompt KV-cache reuse).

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
pub const DEFAULT_LOCAL_PORT: u16 = 8080;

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
        let mut cmd = Command::new(&assets.server_exe);
        let threads = (std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            / 2)
            .clamp(4, 10);
        let batch_threads = (threads + 2).min(12);

        cmd.arg("-m")
            .arg(&assets.model_gguf)
            .arg("-ngl")
            .arg("99")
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
            .arg("--alias")
            .arg(&assets.model_name);

        if let Some(mm) = &assets.mmproj_gguf {
            cmd.arg("--mmproj")
                .arg(mm)
                .arg("--mmproj-offload")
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
            .creation_flags(CREATE_NO_WINDOW);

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
                return Ok(Self {
                    child: Some(child),
                    job,
                    port,
                    endpoint: format!("http://127.0.0.1:{port}/v1/chat/completions"),
                    model_name: assets.model_name.clone(),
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

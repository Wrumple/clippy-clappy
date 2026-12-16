//! Managed local Vulkan `llama-server` launcher (zero flashing console windows, AMD Radeon /
//! Intel / NVIDIA Vulkan GPU offload, Flash Attention, prompt KV-cache reuse).

use crate::transport::HttpClient;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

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

/// Locate installed `llama-server.exe` and the best local GGUF + `mmproj` pair on disk.
pub fn find_installed_assets() -> Option<LocalModelAssets> {
    let root = app_data_root()?;
    let llama_dir = root.join("llama");
    let server_exe = [
        llama_dir.join("llama-server.exe"),
        PathBuf::from("llama-server.exe"),
    ]
    .into_iter()
    .find(|p| p.is_file())?;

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

/// RAII handle for a managed `llama-server.exe` child process.
/// Automatically stops the child on Drop unless `detach()` is called.
pub struct ManagedLlamaServer {
    child: Option<Child>,
    pub port: u16,
    pub endpoint: String,
    pub model_name: String,
}

impl ManagedLlamaServer {
    pub fn start(assets: &LocalModelAssets, port: u16, ctx_size: u32) -> Result<Self, String> {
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
            .arg("f16")
            .arg("-ctv")
            .arg("f16")
            .arg("-cram")
            .arg("2048")
            .arg("-t")
            .arg(threads.to_string())
            .arg("-tb")
            .arg(batch_threads.to_string())
            .arg("--parallel")
            .arg("1")
            .arg("--no-ui")
            .arg("--alias")
            .arg(&assets.model_name);

        if let Some(mm) = &assets.mmproj_gguf {
            cmd.arg("--mmproj")
                .arg(mm)
                .arg("--mmproj-offload")
                .arg("--image-max-tokens")
                .arg("768");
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

        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline {
            if let Ok(Some(status)) = child.try_wait() {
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
                    port,
                    endpoint: format!("http://127.0.0.1:{port}/v1/chat/completions"),
                    model_name: assets.model_name.clone(),
                });
            }
            std::thread::sleep(Duration::from_millis(120));
        }
        let _ = child.kill();
        Err("timed out waiting for local llama-server /health".into())
    }

    pub fn detach(mut self) {
        self.child = None;
    }
}

impl Drop for ManagedLlamaServer {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

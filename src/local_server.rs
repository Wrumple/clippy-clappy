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
    /// Optional matching speculative draft / DFlash GGUF sitting beside the model.
    pub draft_gguf: Option<PathBuf>,
    /// Optional Clippy Clappy GGUF LoRA adapter (`--lora` or auto-matched `*clappy*lora*.gguf`).
    pub lora_gguf: Option<PathBuf>,
    pub model_name: String,
}

impl LocalModelAssets {
    /// Tokens the server keeps. Planner models share a 16K unified pool across 4 dedicated slots
    /// (vision, planner, splitter, yes/no checks) so none evicts another's KV prefix.
    pub fn ctx_size(&self) -> u32 {
        if self.plans() { 16_384 } else { 4_096 }
    }

    pub fn plans(&self) -> bool {
        crate::providers::gui_owl::supports_planner(&self.model_name) || self.is_clappy_tuned()
    }

    /// Sparse Mixture-of-Experts models whose hot experts can live in GPU cache (`--moe-cache-fit`).
    pub fn is_moe(&self) -> bool {
        let low = self.model_name.to_ascii_lowercase();
        let plain = low.replace(['-', '_', '.'], "");
        plain.contains("a3b")
            || plain.contains("a4b")
            || plain.contains("a7b")
            || plain.contains("a22b")
            || plain.contains("35b")
            || plain.contains("30b")
            || plain.contains("26b")
            || low.contains("moe")
    }

    /// Models shipping an in-GGUF Multi-Token Prediction (`nextn`) block for zero-extra-file drafting.
    pub fn has_in_model_mtp(&self) -> bool {
        let plain = self.model_name.to_ascii_lowercase().replace(['-', '_', '.'], "");
        plain.contains("qwen4") || plain.contains("qwen38")
    }

    /// Whether a Clippy Clappy specialist LoRA or fine-tuned checkpoint is active.
    pub fn is_clappy_tuned(&self) -> bool {
        self.lora_gguf.is_some()
            || self.model_name.to_ascii_lowercase().contains("clappy")
    }
}

/// Optional flags supported by the installed `llama-server.exe` (probed once from `--help`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ServerCaps {
    pub kv_unified: bool,
    pub cache_reuse: bool,
    pub reasoning_budget: bool,
    pub load_mode: bool,
    pub spec_type: bool,
    pub moe_cache_fit: bool,
    pub lora: bool,
}

impl ServerCaps {
    pub fn parse(help_text: &str) -> Self {
        Self {
            kv_unified: help_text.contains("--kv-unified"),
            cache_reuse: help_text.contains("--cache-reuse"),
            reasoning_budget: help_text.contains("--reasoning-budget"),
            load_mode: help_text.contains("--load-mode"),
            spec_type: help_text.contains("--spec-type"),
            moe_cache_fit: help_text.contains("--moe-cache-fit"),
            lora: help_text.contains("--lora "),
        }
    }
}

/// Signature of a `llama-server.exe` binary (`size:mtime_secs`) used to validate disk caches.
fn exe_signature(path: &Path) -> Option<String> {
    let m = std::fs::metadata(path).ok()?;
    let mt = m
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    Some(format!("{}:{mt}", m.len()))
}

fn caps_cache_path(server_exe: &Path) -> PathBuf {
    server_exe.parent().unwrap_or_else(|| Path::new(".")).join("caps.json")
}

/// Probe `llama-server --help` once per executable version (persisted in `caps.json` beside the
/// binary so cold starts skip spawning `llama-server --help`, saving ~300-600 ms).
pub fn server_caps(server_exe: &Path) -> ServerCaps {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, ServerCaps>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(g) = cache.lock()
        && let Some(&caps) = g.get(server_exe)
    {
        return caps;
    }
    let sig = exe_signature(server_exe);
    let cache_file = caps_cache_path(server_exe);
    if let Some(ref s) = sig
        && let Ok(raw) = std::fs::read_to_string(&cache_file)
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw)
        && v.get("sig").and_then(|x| x.as_str()) == Some(s.as_str())
    {
        let b = |k: &str| v.get(k).and_then(|x| x.as_bool()).unwrap_or(false);
        let caps = ServerCaps {
            kv_unified: b("kv_unified"),
            cache_reuse: b("cache_reuse"),
            reasoning_budget: b("reasoning_budget"),
            load_mode: b("load_mode"),
            spec_type: b("spec_type"),
            moe_cache_fit: b("moe_cache_fit"),
            lora: b("lora"),
        };
        if let Ok(mut g) = cache.lock() {
            g.insert(server_exe.to_path_buf(), caps);
        }
        return caps;
    }
    let caps = Command::new(server_exe)
        .arg("--help")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map(|o| {
            let mut text = String::from_utf8_lossy(&o.stdout).into_owned();
            text.push_str(&String::from_utf8_lossy(&o.stderr));
            ServerCaps::parse(&text)
        })
        .unwrap_or_default();
    if let Some(s) = sig {
        let j = serde_json::json!({
            "sig": s,
            "kv_unified": caps.kv_unified,
            "cache_reuse": caps.cache_reuse,
            "reasoning_budget": caps.reasoning_budget,
            "load_mode": caps.load_mode,
            "spec_type": caps.spec_type,
            "moe_cache_fit": caps.moe_cache_fit,
            "lora": caps.lora,
        });
        let _ = std::fs::write(&cache_file, j.to_string());
    }
    if let Ok(mut g) = cache.lock() {
        g.insert(server_exe.to_path_buf(), caps);
    }
    caps
}

/// Integrated GPUs share system RAM with the CPU and should not disable host-visible vidmem
/// or push oversized compute buffers.
fn is_integrated_gpu(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    low.contains("880m")
        || low.contains("890m")
        || low.contains("780m")
        || low.contains("760m")
        || low.contains("680m")
        || low.contains("radeon graphics")
        || low.contains("radeon(tm) graphics")
        || low.contains("vega")
        || low.contains("intel(r) uhd")
        || low.contains("intel(r) iris")
        || low.contains("basic render")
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

/// Model files that stay where another program keeps them: one path a line in
/// `models\\elsewhere.txt`, a `.gguf` or the folder it is in. Saves a second copy of gigabytes.
const ELSEWHERE: &str = "elsewhere.txt";

fn ggufs_in(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gguf")))
        .collect()
}

fn file_low(p: &Path) -> String {
    p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase()
}

/// Which model is used first: fine-tuned Clippy Clappy models, then modern MoE/planner VLMs
/// (Qwen4, Qwen3.5/3.8, Gemma 4, GUI-Owl-1.5 8B/32B, Qwen3-VL 8B), then compact screen models.
fn model_rank(name: &str) -> (u8, u8) {
    let plain = name.replace(['-', '_', '.'], "");
    let fam = if name.contains("clappy") {
        0
    } else if plain.contains("qwen4") {
        1
    } else if plain.contains("qwen35") || plain.contains("qwen38") {
        2
    } else if plain.contains("gemma4") {
        3
    } else if name.contains("gui-owl-1.5") && (plain.contains("32b") || plain.contains("8b")) {
        4
    } else if plain.contains("qwen3vl8b") || plain.contains("qwen3vl") {
        5
    } else if name.contains("muse-glimmer") || name.contains("ui-tars") || name.contains("dust-research") {
        6
    } else if name.contains("gui-owl-1.5") {
        7
    } else if name.contains("fara1.5") || name.contains("fara-1.5") {
        8
    } else if name.contains("mai-ui") {
        9
    } else if name.contains("holo2") {
        10
    } else if plain.contains("qwen3") {
        11
    } else {
        15
    };
    let quant = if name.contains("i1-q4_k_m") {
        0
    } else if name.contains("ud-q4_k_xl") || name.contains("q4_k_m") {
        1
    } else if name.contains("iq4_xs") || name.contains("iq4_nl") {
        2
    } else if name.contains("q5_k_m") {
        3
    } else if name.contains("q4_k_s") {
        4
    } else {
        5
    };
    (fam, quant)
}

/// Files that sit alongside a model GGUF and must not be launched as standalone models.
fn is_auxiliary_gguf(low: &str) -> bool {
    if low.contains("mmproj")
        || low.contains("imatrix")
        || low.contains("dflash")
        || low.contains("-draft")
        || low.starts_with("draft-")
        || low.contains("lora")
        || low.contains("engram")
        || low.contains("_vae")
        || low.contains("-vae")
    {
        return true;
    }
    // Multi-part split GGUFs: only shard 00001 is passed to `-m`.
    if let Some((_, rest)) = low.split_once("-000")
        && let Some((num, _)) = rest.split_once("-of-")
        && num.len() == 2
        && num.chars().all(|c| c.is_ascii_digit())
        && num != "01"
    {
        return true;
    }
    false
}

fn stem_words(p: &Path) -> Vec<String> {
    file_low(p)
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| {
            !w.is_empty()
                && !["gguf", "mmproj", "instruct", "dflash", "draft", "lora", "clappy"].contains(w)
        })
        .map(str::to_string)
        .collect()
}

/// The picture half that belongs to `model`: the one in its folder that shares the most of its
/// name, the full f16 one where two do (crisper pointing).
fn mmproj_for(model: &Path, files: &[PathBuf]) -> Option<PathBuf> {
    let own = stem_words(model);
    files
        .iter()
        .filter(|p| p.parent() == model.parent() && file_low(p).contains("mmproj"))
        .max_by_key(|p| {
            let shared = stem_words(p).iter().filter(|w| own.contains(w)).count();
            (shared, file_low(p).contains("f16"), std::cmp::Reverse(file_low(p)))
        })
        .cloned()
}

/// Matching speculative draft / DFlash GGUF in the same folder (`dflash-*.gguf`, `draft-*.gguf`).
fn draft_for(model: &Path, files: &[PathBuf]) -> Option<PathBuf> {
    let own = stem_words(model);
    files
        .iter()
        .filter(|p| {
            let n = file_low(p);
            p.parent() == model.parent() && (n.contains("dflash") || n.starts_with("draft-") || n.contains("-draft"))
        })
        .filter(|p| stem_words(p).iter().filter(|w| own.contains(w)).count() >= 2)
        .max_by_key(|p| stem_words(p).iter().filter(|w| own.contains(w)).count())
        .cloned()
}

fn size_tag(words: &[String]) -> Option<&str> {
    words.iter().map(String::as_str).find(|w| {
        w.ends_with('b')
            && w.len() >= 2
            && w.len() <= 4
            && w[..w.len() - 1].chars().all(|c| c.is_ascii_digit())
    })
}

/// Matching Clippy Clappy LoRA adapter (`*clappy*lora*.gguf`) for this model.
/// Refuses cross-size mismatches (e.g. a 4B LoRA will never load onto an 8B model).
fn lora_for(model: &Path, files: &[PathBuf]) -> Option<PathBuf> {
    let own = stem_words(model);
    let own_size = size_tag(&own);
    files
        .iter()
        .filter(|p| {
            let n = file_low(p);
            n.contains("lora") && n.contains("clappy")
        })
        .filter(|p| {
            let w = stem_words(p);
            if w.is_empty() {
                return true;
            }
            if let Some(ls) = size_tag(&w)
                && own_size != Some(ls)
            {
                return false;
            }
            let shared = w.iter().filter(|x| own.contains(x)).count();
            shared >= w.len().min(2)
        })
        .max_by_key(|p| stem_words(p).iter().filter(|w| own.contains(w)).count())
        .cloned()
}

/// Every model of `files`, best first, each with its own picture half, draft model, and LoRA.
/// An adapter only decides between two of a kind: over real windows (`tests/bench/bench.py`) the
/// trained 4B got 76 of 93 tasks right and the untrained Qwen3-VL-8B 94 of 99, as fast.
fn models_of(server_exe: &Path, files: &[PathBuf]) -> Vec<LocalModelAssets> {
    let mut out: Vec<LocalModelAssets> = files
        .iter()
        .filter(|p| !is_auxiliary_gguf(&file_low(p)))
        .map(|m| LocalModelAssets {
            server_exe: server_exe.to_path_buf(),
            mmproj_gguf: mmproj_for(m, files),
            draft_gguf: draft_for(m, files),
            lora_gguf: lora_for(m, files),
            model_name: m.file_stem().and_then(|s| s.to_str()).unwrap_or("local-vlm").to_string(),
            model_gguf: m.clone(),
        })
        .collect();
    out.sort_by_key(|a| {
        let (family, quant) = model_rank(&file_low(&a.model_gguf));
        (family, a.lora_gguf.is_none(), quant, file_low(&a.model_gguf))
    });
    out
}

/// Locate installed `llama-server.exe` strictly under `%LOCALAPPDATA%\ClippyClappy\llama\`
/// (never falls back to untrusted CWD!) and the models on disk, best first.
pub fn installed_models() -> Vec<LocalModelAssets> {
    let Some(root) = app_data_root() else { return Vec::new() };
    let server_exe = root.join("llama").join("llama-server.exe");
    if !server_exe.is_file() {
        return Vec::new();
    }
    let dir = root.join("models");
    let mut files = ggufs_in(&dir);
    for line in std::fs::read_to_string(dir.join(ELSEWHERE)).unwrap_or_default().lines() {
        let p = PathBuf::from(line.trim().trim_matches('"'));
        if !p.is_absolute() {
            continue;
        }
        if p.is_dir() {
            files.extend(ggufs_in(&p));
        } else if p.is_file() {
            files.extend(
                p.parent()
                    .map(ggufs_in)
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|f| {
                        let n = file_low(f);
                        *f == p
                            || n.contains("mmproj")
                            || n.contains("dflash")
                            || n.starts_with("draft-")
                            || (n.contains("lora") && n.contains("clappy"))
                    }),
            );
        }
    }
    models_of(&server_exe, &files)
}

/// The best model that fits the card as it is now; with no room for any, the smallest.
fn best_that_fits(models: Vec<LocalModelAssets>, devices: &[GpuDevice], display: Option<&str>, want: Option<&str>) -> Option<LocalModelAssets> {
    let fits = |m: &LocalModelAssets| matches!(choose_placement(devices, display, want, need_mib(m)), Placement::Card(_));
    if let Some(i) = models.iter().position(fits) {
        return models.into_iter().nth(i);
    }
    models.into_iter().min_by_key(need_mib)
}

/// The model to run, chosen for the card's free memory when there is more than one.
pub fn find_installed_assets() -> Option<LocalModelAssets> {
    let mut models = installed_models();
    if models.len() < 2 {
        return models.pop();
    }
    let devices = list_devices(&models[0].server_exe);
    best_that_fits(models, &devices, display_adapter().as_deref(), std::env::var(DEVICE_ENV).ok().as_deref())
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

/// Card memory every program together holds, by card name, as Windows counts it.
///
/// `llama-server` prints what one program could still have, not what is unused: on a Radeon with
/// 12.8 GB taken by another program's model it said 19.6 of 20 GB free. Loaded on top of that,
/// both models spill and crawl (0.2 s an answer became 20).
fn card_memory_used() -> Vec<(String, u64)> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
    use windows::Win32::System::Performance::{
        PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_LARGE, PDH_HCOUNTER, PDH_HQUERY, PdhAddEnglishCounterW, PdhCloseQuery,
        PdhCollectQueryData, PdhGetFormattedCounterArrayW, PdhOpenQueryW,
    };
    use windows::core::{PCWSTR, w};
    let mut by_luid: Vec<(String, u64)> = Vec::new();
    // SAFETY: a query opened, read into a buffer of the size it asks for, and closed.
    unsafe {
        let mut query = PDH_HQUERY::default();
        if PdhOpenQueryW(PCWSTR::null(), 0, &mut query) != 0 {
            return Vec::new();
        }
        let mut counter = PDH_HCOUNTER::default();
        if PdhAddEnglishCounterW(query, w!(r"\GPU Adapter Memory(*)\Dedicated Usage"), 0, &mut counter) == 0
            && PdhCollectQueryData(query) == 0
        {
            let (mut bytes, mut count) = (0u32, 0u32);
            PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &mut bytes, &mut count, None);
            // u64s, so the items that start the buffer are aligned
            let mut buf = vec![0u64; bytes as usize / 8 + 1];
            let items = buf.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
            if bytes > 0 && PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &mut bytes, &mut count, Some(items)) == 0 {
                for item in std::slice::from_raw_parts(items, count as usize) {
                    let name = item.szName.to_string().unwrap_or_default().to_ascii_lowercase();
                    by_luid.push((name, item.FmtValue.Anonymous.largeValue.max(0) as u64 >> 20));
                }
            }
        }
        PdhCloseQuery(query);
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else { return Vec::new() };
        (0..)
            .map_while(|i| factory.EnumAdapters1(i).ok())
            .filter_map(|a| a.GetDesc1().ok())
            .filter_map(|d| {
                let luid = format!("luid_0x{:08x}_0x{:08x}", d.AdapterLuid.HighPart, d.AdapterLuid.LowPart);
                let used = by_luid.iter().filter(|(n, _)| n.starts_with(&luid)).map(|(_, mib)| mib).sum();
                let len = d.Description.iter().position(|&c| c == 0).unwrap_or(d.Description.len());
                by_luid
                    .iter()
                    .any(|(n, _)| n.starts_with(&luid))
                    .then(|| (String::from_utf16_lossy(&d.Description[..len]).trim().to_string(), used))
            })
            .collect()
    }
}

/// What is free is the smaller of what the server prints and what Windows leaves over.
fn truly_free(mut devices: Vec<GpuDevice>, used: &[(String, u64)]) -> Vec<GpuDevice> {
    for d in &mut devices {
        if let Some((_, mib)) = used.iter().find(|(name, _)| same_card(name, &d.name)) {
            d.free_mib = d.free_mib.min(d.total_mib.saturating_sub(*mib));
        }
    }
    devices
}

/// Fingerprint of DXGI hardware adapters (`description:dedicated_mib:luid`) so the cached Vulkan
/// device list invalidates automatically if an eGPU, monitor GPU, or driver changes.
fn dxgi_adapter_fingerprint() -> Option<String> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
    unsafe {
        let factory = CreateDXGIFactory1::<IDXGIFactory1>().ok()?;
        let mut parts = Vec::new();
        for i in 0..16 {
            let Ok(a) = factory.EnumAdapters1(i) else { break };
            let Ok(d) = a.GetDesc1() else { continue };
            let len = d.Description.iter().position(|&c| c == 0).unwrap_or(d.Description.len());
            let name = String::from_utf16_lossy(&d.Description[..len]).trim().to_string();
            parts.push(format!(
                "{}:{}:{:08x}{:08x}",
                name,
                d.DedicatedVideoMemory >> 20,
                d.AdapterLuid.HighPart,
                d.AdapterLuid.LowPart
            ));
        }
        (!parts.is_empty()).then(|| parts.join("|"))
    }
}

fn devices_cache_path(server_exe: &Path) -> PathBuf {
    server_exe.parent().unwrap_or_else(|| Path::new(".")).join("devices.json")
}

/// The graphics devices this `llama-server` can use (none when it lists none or can't be run).
/// Caches static Vulkan device IDs + totals in `devices.json` keyed by `(llama-server sig, DXGI
/// adapter fingerprint)` and always reads live VRAM usage from Windows PDH/DXGI (~15 ms instead
/// of spawning `llama-server --list-devices` for 2-4 s on every start).
pub fn list_devices(server_exe: &Path) -> Vec<GpuDevice> {
    use std::io::Read;
    use std::sync::{Mutex, OnceLock};
    // Short in-process cache (2 s) so find_installed_assets + worth_starting + start_inner
    // share one measurement instead of repeating it back-to-back.
    type CachedDevices = (PathBuf, Instant, Vec<GpuDevice>);
    static MEM_CACHE: OnceLock<Mutex<Option<CachedDevices>>> = OnceLock::new();
    let mem = MEM_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(g) = mem.lock()
        && let Some((p, at, devs)) = g.as_ref()
        && p == server_exe
        && at.elapsed() < Duration::from_secs(2)
    {
        return devs.clone();
    }

    let sig = exe_signature(server_exe);
    let fp = dxgi_adapter_fingerprint();
    let cache_file = devices_cache_path(server_exe);
    let used = card_memory_used();

    if let (Some(s), Some(f)) = (&sig, &fp)
        && let Ok(raw) = std::fs::read_to_string(&cache_file)
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw)
        && v.get("sig").and_then(|x| x.as_str()) == Some(s.as_str())
        && v.get("fp").and_then(|x| x.as_str()) == Some(f.as_str())
        && let Some(arr) = v.get("devices").and_then(|x| x.as_array())
    {
        let cached: Vec<GpuDevice> = arr
            .iter()
            .filter_map(|d| {
                let total = d.get("total_mib")?.as_u64()?;
                let base_free = d.get("base_free_mib").and_then(|x| x.as_u64()).unwrap_or(total);
                Some(GpuDevice {
                    id: d.get("id")?.as_str()?.to_string(),
                    name: d.get("name")?.as_str()?.to_string(),
                    total_mib: total,
                    free_mib: base_free,
                })
            })
            .collect();
        if !cached.is_empty() {
            let live = truly_free(cached, &used);
            if let Ok(mut g) = mem.lock() {
                *g = Some((server_exe.to_path_buf(), Instant::now(), live.clone()));
            }
            return live;
        }
    }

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
    let parsed = parse_devices(&reader.join().unwrap_or_default());
    if !parsed.is_empty()
        && let (Some(s), Some(f)) = (sig, fp)
    {
        let devs_json: Vec<serde_json::Value> = parsed
            .iter()
            .map(|d| {
                // Store max headroom (free + currently used by OS) as baseline so live subtraction stays accurate.
                let cur_used = used
                    .iter()
                    .find(|(nm, _)| same_card(nm, &d.name))
                    .map_or(0, |(_, m)| *m);
                let base_free = d.free_mib.saturating_add(cur_used).min(d.total_mib);
                serde_json::json!({
                    "id": d.id,
                    "name": d.name,
                    "total_mib": d.total_mib,
                    "base_free_mib": base_free,
                })
            })
            .collect();
        let j = serde_json::json!({ "sig": s, "fp": f, "devices": devs_json });
        let _ = std::fs::write(&cache_file, j.to_string());
    }
    let live = truly_free(parsed, &used);
    if let Ok(mut g) = mem.lock() {
        *g = Some((server_exe.to_path_buf(), Instant::now(), live.clone()));
    }
    live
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
    // the planner's longer context takes about another gigabyte
    files.div_ceil(1024 * 1024) + CARD_HEADROOM_MIB * if assets.plans() { 2 } else { 1 }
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
    if norm(a) == norm(b) {
        return true;
    }
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => norm(&ca) == norm(&cb),
        _ => false,
    }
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
    if !port_in_use(port) {
        return false;
    }
    let client = HttpClient::new(true);
    let url = format!("http://127.0.0.1:{port}/health");
    matches!(client.get(&url, &[], Duration::from_millis(300)), Ok((200, _)))
}

fn port_in_use(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, Duration::from_millis(45)).is_ok()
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
        let caps = server_caps(&assets.server_exe);
        let mut placement = placement_now(assets);
        let mut use_moe_fit = false;
        // For sparse MoE models on custom llama.cpp builds with `--moe-cache-fit`, keep hot
        // experts on the GPU rather than falling all the way back to CPU when VRAM is tight.
        if matches!(placement, Placement::Cpu { .. }) && caps.moe_cache_fit && assets.is_moe() {
            let want = std::env::var(DEVICE_ENV).ok();
            let cpu_asked = want
                .as_deref()
                .map(str::trim)
                .is_some_and(|w| w.eq_ignore_ascii_case("cpu") || w.eq_ignore_ascii_case("none"));
            if !cpu_asked {
                let devices = list_devices(&assets.server_exe);
                let min_vram = (need_mib(assets) * 55 / 100).max(6_144);
                if let Placement::Card(d) =
                    choose_placement(&devices, display_adapter().as_deref(), want.as_deref(), min_vram)
                {
                    placement = Placement::Card(d);
                    use_moe_fit = true;
                }
            }
        }
        let on_card = matches!(placement, Placement::Card(_));
        let discrete_card = match &placement {
            Placement::Card(d) => !is_integrated_gpu(&d.name),
            Placement::Cpu { .. } => false,
        };
        let mut cmd = Command::new(&assets.server_exe);
        let threads = (std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            / 2)
            .clamp(4, 10);
        let batch_threads = (threads + 2).min(12);

        // Dedicated slots prevent KV-cache thrashing: Slot 0 = vision, Slot 1 = planner.txt,
        // Slot 2 = split.txt, Slot 3 = yes/no checks & UIA router.
        let (parallel, effective_ctx) = if assets.plans() {
            if caps.kv_unified {
                (4u32, ctx_size.max(16_384))
            } else {
                (3u32, ctx_size.max(12_288))
            }
        } else {
            (2u32, ctx_size)
        };
        let (batch, ubatch) = if discrete_card { ("4096", "1024") } else { ("2048", "512") };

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
            .arg(effective_ctx.to_string())
            .arg("--batch-size")
            .arg(batch)
            .arg("--ubatch-size")
            .arg(ubatch)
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
            .arg(parallel.to_string())
            .arg("--no-ui")
            // the first command is the warm-up: llama.cpp's own empty run costs 1.6 s of a start
            .arg("--no-warmup")
            .arg("--alias")
            .arg(&assets.model_name);

        if caps.kv_unified && assets.plans() {
            cmd.arg("--kv-unified");
        }
        if caps.cache_reuse {
            cmd.arg("--cache-reuse").arg("256");
        }
        if caps.reasoning_budget {
            // Instantaneous action output: never burn hundreds of <think> tokens on clicks/plans.
            cmd.arg("--reasoning-budget").arg("0");
        }
        if on_card && caps.load_mode {
            cmd.arg("-lm").arg("none");
        }
        if use_moe_fit {
            cmd.arg("--moe-cache-fit");
        }

        // Speculative decoding (DFlash/draft GGUF or in-model MTP) when card headroom allows.
        let spec_env = std::env::var("CLIPPY_CLAPPY_SPEC").ok();
        let spec_disabled = spec_env.as_deref().is_some_and(|s| s.eq_ignore_ascii_case("none") || s == "0");
        if on_card && caps.spec_type && !spec_disabled {
            let free_mib = match &placement {
                Placement::Card(d) => d.free_mib,
                Placement::Cpu { .. } => 0,
            };
            let mut wired_spec = false;
            if let Some(draft) = &assets.draft_gguf {
                let draft_mib = std::fs::metadata(draft).map(|m| m.len()).unwrap_or(0).div_ceil(1024 * 1024);
                if free_mib >= need_mib(assets) + draft_mib + 512 {
                    let n = file_low(draft);
                    let kind = if n.contains("dflash2") {
                        "draft-dflash2"
                    } else if n.contains("dflash") {
                        "draft-dflash"
                    } else {
                        "draft-simple"
                    };
                    cmd.arg("--spec-type")
                        .arg(kind)
                        .arg("--spec-draft-model")
                        .arg(draft);
                    wired_spec = true;
                }
            }
            if !wired_spec && !use_moe_fit && assets.has_in_model_mtp() {
                cmd.arg("--spec-type")
                    .arg("draft-mtp")
                    .arg("--spec-draft-n-max")
                    .arg("2")
                    .arg("--spec-draft-n-ubatch")
                    .arg("64");
                wired_spec = true;
            }
            if !wired_spec && spec_env.as_deref().is_some_and(|s| s.eq_ignore_ascii_case("ngram")) {
                cmd.arg("--spec-type").arg("ngram-cache");
            }
        }

        if let Some(lora) = &assets.lora_gguf
            && caps.lora
            && lora.is_file()
        {
            cmd.arg("--lora").arg(lora);
        }

        if let Some(mm) = &assets.mmproj_gguf {
            cmd.arg("--mmproj")
                .arg(mm)
                .arg(if on_card { "--mmproj-offload" } else { "--no-mmproj-offload" })
                .arg("--image-max-tokens")
                .arg("512");
        }

        // Measured +15-27% Vulkan throughput on AMD/discrete GPUs; caller env vars still win.
        if on_card {
            for (k, v) in [
                ("GGML_VK_ALLOW_GRAPHICS_QUEUE", "1"),
                ("GGML_VK_FORCE_STREAM_K", "1"),
                ("GGML_VK_ASYNC_USE_TRANSFER_QUEUE", "1"),
            ] {
                if std::env::var_os(k).is_none() {
                    cmd.env(k, v);
                }
            }
            if discrete_card && std::env::var_os("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM").is_none() {
                cmd.env("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM", "1");
            }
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
            std::thread::sleep(Duration::from_millis(25));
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
    fn memory_another_program_holds_is_not_free() {
        let two = || vec![card("Vulkan0", "AMD Radeon RX 7900 XT", 20464, 19652), card("Vulkan1", "Quadro RTX 4000", 8192, 7900)];
        let free = |used: &[(&str, u64)]| {
            let used: Vec<(String, u64)> = used.iter().map(|(n, m)| (n.to_string(), *m)).collect();
            truly_free(two(), &used).iter().map(|d| d.free_mib).collect::<Vec<_>>()
        };
        assert_eq!(free(&[("AMD Radeon(TM) RX 7900 XT", 12776), ("Microsoft Basic Render Driver", 0)]), [7688, 7900]);
        assert_eq!(free(&[("AMD Radeon RX 7900 XT", 100)]), [19652, 7900], "never more than the server says");
        assert_eq!(free(&[("AMD Radeon RX 7900 XT", 30000)]), [0, 7900]);
        assert_eq!(free(&[]), [19652, 7900]);
        // and on this PC the counter answers without a fault
        let _ = card_memory_used();
    }

    #[test]
    fn each_model_gets_its_own_picture_half_and_the_planner_comes_first() {
        let dir = Path::new(r"C:\m");
        let files: Vec<PathBuf> = [
            "GUI-Owl-1.5-4B-Instruct.i1-Q4_K_M.gguf",
            "GUI-Owl-1.5-4B-Instruct.mmproj-f16.gguf",
            "GUI-Owl-1.5-4B-Instruct.mmproj-Q8_0.gguf",
            "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            "mmproj-Qwen3VL-8B-Instruct-F16.gguf",
            "Qwen3VL-8B.imatrix.gguf",
        ]
        .iter()
        .map(|n| dir.join(n))
        .collect();
        let got = models_of(Path::new("s.exe"), &files);
        let half = |m: &LocalModelAssets| file_low(m.mmproj_gguf.as_deref().unwrap());
        assert_eq!(got.iter().map(|m| m.model_name.as_str()).collect::<Vec<_>>(), ["Qwen3VL-8B-Instruct-Q4_K_M", "GUI-Owl-1.5-4B-Instruct.i1-Q4_K_M"]);
        assert_eq!(half(&got[0]), "mmproj-qwen3vl-8b-instruct-f16.gguf");
        assert_eq!(half(&got[1]), "gui-owl-1.5-4b-instruct.mmproj-f16.gguf");
        // a picture half in another folder is another model's
        assert_eq!(mmproj_for(Path::new(r"C:\n\Qwen3VL-8B-Instruct-Q4_K_M.gguf"), &files), None);
    }

    #[test]
    fn a_card_with_little_room_gets_the_smaller_model() {
        let dir = std::env::temp_dir().join(format!("clappy-fit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let sized = |name: &str, mib: u64| {
            let p = dir.join(name);
            std::fs::File::create(&p).unwrap().set_len(mib << 20).unwrap();
            LocalModelAssets {
                server_exe: "s".into(),
                model_gguf: p,
                mmproj_gguf: None,
                draft_gguf: None,
                lora_gguf: None,
                model_name: name.into(),
            }
        };
        let both = [sized("big", 9), sized("small", 2)];
        let pick = |free: u64| {
            best_that_fits(both.to_vec(), &[card("Vulkan0", "X", 20_000, free)], Some("X"), None).unwrap().model_name
        };
        assert_eq!(pick(CARD_HEADROOM_MIB + 9), "big");
        assert_eq!(pick(CARD_HEADROOM_MIB + 8), "small");
        assert_eq!(pick(10), "small");
        let _ = std::fs::remove_dir_all(dir);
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

    #[test]
    fn modern_moe_models_draft_and_clappy_loras_are_ranked_and_matched() {
        let dir = Path::new(r"C:\m");
        let files: Vec<PathBuf> = [
            "GUI-Owl-1.5-4B-Instruct.i1-Q4_K_M.gguf",
            "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            "GUI-Owl-1.5-8B-Instruct-Q4_K_M.gguf",
            "Qwen4-35B-A3B-UD-IQ4_XS.gguf",
            "mmproj-Qwen4-35B-A3B-BF16.gguf",
            "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
            "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
            "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
            "clappy-qwen4-35b-lora.gguf",
            "random-uncensored-lora.gguf",
            "DeepSeek-00002-of-00006.gguf",
        ]
        .iter()
        .map(|n| dir.join(n))
        .collect();
        let got = models_of(Path::new("s.exe"), &files);
        let names: Vec<&str> = got.iter().map(|m| m.model_name.as_str()).collect();
        assert_eq!(
            names,
            [
                "Qwen4-35B-A3B-UD-IQ4_XS",
                "GUI-Owl-1.5-8B-Instruct-Q4_K_M",
                "Qwen3VL-8B-Instruct-Q4_K_M",
                "Muse-Glimmer-1.5-30B-UD-Q4_K_XL",
                "GUI-Owl-1.5-4B-Instruct.i1-Q4_K_M",
            ]
        );
        assert_eq!(file_low(got[0].lora_gguf.as_deref().unwrap()), "clappy-qwen4-35b-lora.gguf");
        assert!(got[0].is_moe() && got[0].has_in_model_mtp() && got[0].is_clappy_tuned());
        assert_eq!(file_low(got[3].draft_gguf.as_deref().unwrap()), "dflash-muse-glimmer-1.5-30b-q4_k_m.gguf");
        assert!(got[3].lora_gguf.is_none(), "non-clappy LoRA is never auto-loaded");
    }

    #[test]
    fn clappy_4b_lora_matches_only_4b_unlocks_planner_and_comes_after_an_8b() {
        let dir = Path::new(r"C:\m");
        let files: Vec<PathBuf> = [
            "GUI-Owl-1.5-4B-Instruct.i1-Q4_K_M.gguf",
            "GUI-Owl-1.5-8B-Instruct-Q4_K_M.gguf",
            "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            "clappy-gui-owl-1.5-4b-lora.gguf",
        ]
        .iter()
        .map(|n| dir.join(n))
        .collect();
        let got = models_of(Path::new("s.exe"), &files);
        let tuned = got.last().unwrap();
        assert_eq!(tuned.model_name, "GUI-Owl-1.5-4B-Instruct.i1-Q4_K_M", "76 of 93 real tasks against the 8B's 94 of 99");
        assert_eq!(file_low(tuned.lora_gguf.as_deref().unwrap()), "clappy-gui-owl-1.5-4b-lora.gguf");
        assert!(tuned.plans(), "RL-tuned 4B with clappy LoRA must unlock full planner");
        assert!(got[..got.len() - 1].iter().all(|m| m.lora_gguf.is_none()), "4B LoRA must never attach to an 8B model");
    }

    #[test]
    fn server_caps_and_integrated_gpu_detection() {
        let caps = ServerCaps::parse("--kv-unified --cache-reuse N --reasoning-budget N --load-mode M --spec-type S --moe-cache-fit --lora F");
        assert!(caps.kv_unified && caps.cache_reuse && caps.reasoning_budget && caps.load_mode && caps.spec_type && caps.moe_cache_fit && caps.lora);
        assert_eq!(ServerCaps::parse("plain build"), ServerCaps::default());
        assert!(is_integrated_gpu("AMD Radeon(TM) 880M Graphics"));
        assert!(!is_integrated_gpu("AMD Radeon RX 7900 XT"));
    }
}

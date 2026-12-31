//! Universal model provider layer:
//! - Auto-discovers local OpenAI-compatible servers (Ollama, llama.cpp / llama-server, LM Studio, vLLM)
//! - Prioritizes 2026 specialized small GUI models (GUI-Owl-1.5, Fara1.5, MAI-UI, Holo2, UI-TARS, Qwen3.5/Qwen3-VL)
//! - Respects `--local-only` strictly (refuses cloud backends before any network I/O)
//! - Unifies multi-turn vision + tool calling across every provider.

pub mod anthropic;
pub mod claude_cli;
pub mod gemini_http;
pub mod gui_owl;
pub mod lazy;
pub mod openai_compat;

use crate::config::{BackendKind, RunConfig};
use crate::tools::ToolCall;
use crate::transport::HttpClient;
use serde_json::Value;
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct LocalServer {
    pub kind: &'static str,
    pub endpoint: String,
    pub models: Vec<String>,
    pub preferred_model: Option<String>,
}

/// Resolved concrete backend + endpoint + model + key.
#[derive(Clone, Debug)]
pub struct ResolvedBackend {
    pub kind: BackendKind,
    pub label: String,
    pub endpoint: String,
    pub model: String,
    pub api_key: Option<String>,
    pub is_local: bool,
}

#[derive(Clone, Debug)]
pub struct TurnFrame {
    pub jpeg: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub grounding_text: Option<String>,
    pub activity_log: Option<String>,
}

#[derive(Clone, Debug)]
pub struct ToolResultMsg {
    pub id: String,
    pub name: String,
    pub output: Value,
}

#[derive(Clone, Debug)]
pub struct ModelTurn {
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
    pub latency_ms: u128,
}

/// Fast text-only UIA element pick (localdive single-pass pattern, ~250-350 ms on local GPU).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UiaPick {
    /// 0-based index into the supplied `UiElement` slice.
    Click(usize),
    /// 0-based index + text to type and submit with Enter.
    ClickAndType(usize, String),
    /// Target is visual/ambiguous/multi-step; fall back to full vision loop.
    NeedVision,
}

/// Dedicated local KV-cache slot for each planner prompt prefix so `planner.txt`, `split.txt`,
/// and short yes/no checks never evict each other on `llama-server`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanSlot {
    /// Main UIA step planner (`planner.txt`, ~2.5K tokens -> Slot 1).
    Main,
    /// Multi-window task splitter (`split.txt`, ~600 tokens -> Slot 2).
    Split,
    /// Short binary / intent classifiers (`FINISHED`, `PART_OF`, `TAKEN`, `DO_OR_TALK` -> Slot 3).
    Check,
}

impl PlanSlot {
    pub fn id(self) -> u32 {
        match self {
            Self::Main => 1,
            Self::Split => 2,
            Self::Check => 3,
        }
    }

    /// Map this logical slot onto a server with `available` slots (`None` when single-slot or
    /// non-llama.cpp servers like Ollama/LM Studio where `id_slot` should be omitted).
    pub fn clamp(self, available: u32) -> Option<u32> {
        if available <= 1 {
            None
        } else {
            Some(self.id().min(available - 1))
        }
    }
}

/// Probe `llama-server`'s `/slots` endpoint once for a local chat URL to learn how many KV slots
/// are configured (`0` when the server does not expose `/slots`, e.g. Ollama / LM Studio / vLLM).
pub fn probe_local_slot_count(chat_endpoint: &str, local_only: bool) -> u32 {
    let base = chat_endpoint
        .split_once("/v1/")
        .map_or(chat_endpoint.trim_end_matches('/'), |(prefix, _)| prefix);
    let url = format!("{base}/slots");
    let client = HttpClient::new(local_only);
    let Ok((200, body)) = client.get(&url, &[], Duration::from_millis(250)) else {
        return 0;
    };
    serde_json::from_str::<Value>(&body)
        .ok()
        .and_then(|v| v.as_array().map(|a| a.len() as u32))
        .unwrap_or(0)
}

/// Probe `llama-server`'s `/lora-adapters` endpoint for active LoRA filenames so clients attaching
/// to a running server automatically detect `clappy` RL adapters (unlocking `plans()` and compact prompts).
pub fn probe_local_lora_names(chat_endpoint: &str, local_only: bool) -> Vec<String> {
    let base = chat_endpoint
        .split_once("/v1/")
        .map_or(chat_endpoint.trim_end_matches('/'), |(prefix, _)| prefix);
    let url = format!("{base}/lora-adapters");
    let client = HttpClient::new(local_only);
    let Ok((200, body)) = client.get(&url, &[], Duration::from_millis(250)) else {
        return Vec::new();
    };
    serde_json::from_str::<Value>(&body)
        .ok()
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default()
        .into_iter()
        .filter(|e| e.get("scale").and_then(Value::as_f64).unwrap_or(1.0) > 0.0)
        .filter_map(|e| {
            let p = e.get("path")?.as_str()?;
            std::path::Path::new(p)
                .file_name()
                .and_then(|n| n.to_str())
                .map(str::to_string)
        })
        .collect()
}

/// Strip markdown code fences or `<think>...</think>` blocks if a cloud or thinking model wraps
/// a planner DSL response.
pub fn clean_planner_reply(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    while let Some(start) = s.find("<think>") {
        if let Some(end) = s[start..].find("</think>") {
            let cut = start + end + "</think>".len();
            s.replace_range(start..cut, "");
        } else {
            s.truncate(start);
            break;
        }
    }
    let s = s.trim();
    if let Some(rest) = s.strip_prefix("```") {
        let after_lang = rest.split_once('\n').map_or(rest, |(_, body)| body);
        let body = after_lang.strip_suffix("```").unwrap_or(after_lang);
        return body.trim().to_string();
    }
    s.to_string()
}

pub trait VisionModelSession {
    fn label(&self) -> &str;
    fn step(
        &mut self,
        user_text: Option<&str>,
        frame: Option<&TurnFrame>,
        tool_results: &[ToolResultMsg],
        on_token: &mut dyn FnMut(&str),
    ) -> Result<ModelTurn, String>;

    /// Optional 2x Zoom-In Crop refinement for tiny/non-UIA click targets.
    fn refine_click_crop(&self, _crop_jpeg: &[u8], _action_hint: &str) -> Option<(i32, i32, u128)> {
        None
    }

    /// How sure the model is that the answer to `question` about this picture is yes, 0 to 1.
    /// `None`: this model can't be asked that way, and is not held to it.
    fn yes(&self, _jpeg: &[u8], _question: &str) -> Option<f32> {
        None
    }

    /// The next steps of a task over a window's controls ([`crate::planner`]): messages in, an
    /// answer held to `grammar` out. `None`: this model is not one that plans.
    fn plan(&self, _messages: &[(&str, &str)], _grammar: &str) -> Option<Result<String, String>> {
        None
    }

    /// Like [`Self::plan`], routed to a dedicated KV-cache slot (`Main`, `Split`, `Check`) so
    /// different prompt prefixes stay warm simultaneously.
    fn plan_in(
        &self,
        messages: &[(&str, &str)],
        grammar: &str,
        _slot: PlanSlot,
    ) -> Option<Result<String, String>> {
        self.plan(messages, grammar)
    }

    /// Whether [`Self::plan`] answers.
    fn plans(&self) -> bool {
        false
    }

    /// Whether this model was fine-tuned on Clippy Clappy's DSL and can skip the long few-shot
    /// preamble for faster prefill.
    fn uses_short_prompt(&self) -> bool {
        false
    }

    /// Inject loop/no-op recovery feedback into the next turn.
    fn push_feedback(&mut self, _note: &str) {}

    /// Pre-warm static system prompt in local server KV cache.
    fn warmup_cache(&self) {}

    /// Whether a model is there to answer (a session that loads one on demand: not yet).
    fn loaded(&self) -> bool {
        true
    }

    /// Start loading the model beside the caller, if it is not loaded.
    fn prepare(&mut self) {}

    /// Wait until the model can answer. Every use of `&self` methods below comes after this.
    fn ensure(&mut self) -> Result<(), String> {
        Ok(())
    }

    /// Whether this provider requires a screen frame on every turn (e.g. GUI-Owl).
    fn requires_frame(&self) -> bool {
        false
    }

    /// Optional fast text-only UIA single-pass router (~250-350 ms, zero image encoding).
    fn pick_uia_action(
        &self,
        _prompt: &str,
        _win_title: &str,
        _elements: &[crate::ground::UiElement],
    ) -> Option<(UiaPick, u128)> {
        None
    }

    /// Text in, text out, under the given instructions: no tools, nothing remembered.
    fn think(&mut self, system: &str, user: &str, _max_tokens: u32) -> Result<(String, u128), String> {
        self.chat_reply(&format!("{system}\n\n{user}"), None, &mut |_| {})
    }

    /// One short answer about one picture (a camera frame): no tools, nothing remembered.
    fn read_image(
        &mut self,
        frame: &TurnFrame,
        question: &str,
        _max_tokens: u32,
    ) -> Result<(String, u128), String> {
        self.chat_reply(question, Some(frame), &mut |_| {})
    }

    /// Conversational voice/text reply (text-only ~300 ms when `frame` is None; visual Q&A when Some).
    fn chat_reply(
        &mut self,
        prompt: &str,
        frame: Option<&TurnFrame>,
        on_token: &mut dyn FnMut(&str),
    ) -> Result<(String, u128), String> {
        let turn = self.step(Some(prompt), frame, &[], on_token)?;
        Ok((turn.text, turn.latency_ms))
    }

    /// Ultra-fast text-only TLDR summary for an inspected coding agent, terminal, or window.
    fn tldr_reply(
        &mut self,
        snapshot_prompt: &str,
        on_token: &mut dyn FnMut(&str),
    ) -> Result<(String, u128), String> {
        self.chat_reply(snapshot_prompt, None, on_token)
    }
}

/// Fast 45 ms loopback TCP probe (listening loopback sockets answer in <1 ms) so discovery never
/// stalls waiting for closed ports.
fn tcp_alive(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, Duration::from_millis(45)).is_ok()
}

fn pick_best_vision_model(models: &[String]) -> Option<String> {
    if models.is_empty() {
        return None;
    }
    // Prefer fine-tuned Clippy Clappy models, modern MoE VLMs, and dedicated GUI models first.
    const VISION_HINTS: &[&str] = &[
        "clappy",
        "qwen4",
        "qwen3.5",
        "qwen3.8",
        "gemma4",
        "gemma-4",
        "gui-owl",
        "fara1.5",
        "fara-1.5",
        "fara",
        "mai-ui",
        "holo2",
        "ui-tars",
        "muse-glimmer",
        "opencua",
        "qwen3-vl",
        "qwen2.5-vl",
        "gemma3",
        "gemma-3",
        "vl",
        "vision",
        "llama4",
        "pixtral",
        "minicpm-v",
        "internvl",
        "moondream",
    ];
    for hint in VISION_HINTS {
        if let Some(m) = models
            .iter()
            .find(|m| m.to_ascii_lowercase().contains(hint))
        {
            return Some(m.clone());
        }
    }
    models.first().cloned()
}

/// Ports of the local inference servers looked for, in order of preference.
const LOCAL_PORTS: &[(&str, u16)] = &[
    ("Ollama", 11434),
    ("llama.cpp", 8080),
    ("llama.cpp", 8081),
    ("LM Studio", 1234),
    ("vLLM/SGLang", 8000),
];

/// Model names in a server's model list: Ollama's `/api/tags` or an OpenAI-style `/v1/models`.
fn model_names(v: &Value) -> Vec<String> {
    let (list, key) = if v["models"].is_array() { (&v["models"], "name") } else { (&v["data"], "id") };
    list.as_array()
        .map(|a| a.iter().filter_map(|m| m[key].as_str().map(str::to_string)).collect())
        .unwrap_or_default()
}

fn probe_local_server(kind: &'static str, port: u16) -> Option<LocalServer> {
    if !tcp_alive(port) {
        return None;
    }
    let url = if kind == "Ollama" {
        format!("http://127.0.0.1:{port}/api/tags")
    } else {
        format!("http://127.0.0.1:{port}/v1/models")
    };
    let Ok((200, body)) = HttpClient::new(true).get(&url, &[], Duration::from_millis(500)) else {
        return None;
    };
    let v = serde_json::from_str::<Value>(&body).ok()?;
    let models = model_names(&v);
    let preferred_model = pick_best_vision_model(&models);
    Some(LocalServer {
        kind,
        endpoint: format!("http://127.0.0.1:{port}/v1/chat/completions"),
        models,
        preferred_model,
    })
}

/// Probe well-known local inference servers on `127.0.0.1` (Ollama, llama.cpp, LM Studio, vLLM).
/// All ports at once: on Windows a closed loopback port takes the whole 150 ms probe, so one
/// after the other cost 600-750 ms of every cold start with no server running.
pub fn discover_local_servers() -> Vec<LocalServer> {
    std::thread::scope(|sc| {
        let probes: Vec<_> = LOCAL_PORTS
            .iter()
            .map(|&(kind, port)| sc.spawn(move || probe_local_server(kind, port)))
            .collect();
        probes.into_iter().filter_map(|h| h.join().ok().flatten()).collect()
    })
}

fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub fn normalize_chat_endpoint(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") || trimmed.ends_with("/messages") {
        trimmed.to_string()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/v1/chat/completions")
    }
}

/// Resolve which model backend to run, strictly enforcing `--local-only`.
pub fn resolve_backend(cfg: &RunConfig) -> Result<ResolvedBackend, String> {
    if let Some(ep) = &cfg.endpoint
        && matches!(cfg.backend, BackendKind::Auto | BackendKind::Custom | BackendKind::Local)
    {
        let url = normalize_chat_endpoint(ep);
        let parsed = crate::transport::parse_url(&url)?;
        let is_local = crate::transport::is_loopback_host(&parsed.host);
        if cfg.local_only && !is_local {
            return Err(format!(
                "blocked by --local-only: endpoint {} is not a loopback address",
                parsed.host
            ));
        }
        let model = cfg
            .model
            .clone()
            .or_else(|| env_nonempty("CLIPPY_CLAPPY_MODEL"))
            .unwrap_or_else(|| "default".into());
        let api_key = cfg.api_key.clone().or_else(|| env_nonempty("OPENAI_API_KEY"));
        let mut label = format!("{} ({model})", if is_local { "Local" } else { "Custom" });
        if is_local {
            let loras = probe_local_lora_names(&url, cfg.local_only);
            if !loras.is_empty() {
                label = format!("{label} + lora:{}", loras.join(","));
            }
        }
        return Ok(ResolvedBackend {
            kind: if is_local {
                BackendKind::Local
            } else {
                BackendKind::Custom
            },
            label,
            endpoint: url,
            model,
            api_key,
            is_local,
        });
    }

    let wanted = cfg.backend;
    if cfg.local_only
        && matches!(
            wanted,
            BackendKind::OpenAi
                | BackendKind::OpenRouter
                | BackendKind::Anthropic
                | BackendKind::ClaudeCode
                | BackendKind::Gemini
        )
    {
        return Err(format!(
            "blocked by --local-only: backend {:?} requires external internet access",
            wanted
        ));
    }

    match wanted {
        BackendKind::Local => resolve_local(cfg),
        BackendKind::OpenAi => {
            let key = cfg
                .api_key
                .clone()
                .or_else(|| env_nonempty("OPENAI_API_KEY"))
                .ok_or("OPENAI_API_KEY is not set")?;
            let model = cfg
                .model
                .clone()
                .unwrap_or_else(|| "gpt-5.4-mini".into());
            Ok(ResolvedBackend {
                kind: BackendKind::OpenAi,
                label: format!("OpenAI ({model})"),
                endpoint: "https://api.openai.com/v1/chat/completions".into(),
                model,
                api_key: Some(key),
                is_local: false,
            })
        }
        BackendKind::OpenRouter => {
            let key = cfg
                .api_key
                .clone()
                .or_else(|| env_nonempty("OPENROUTER_API_KEY"))
                .ok_or("OPENROUTER_API_KEY is not set")?;
            let model = cfg
                .model
                .clone()
                .unwrap_or_else(|| "google/gemini-2.5-flash".into());
            Ok(ResolvedBackend {
                kind: BackendKind::OpenRouter,
                label: format!("OpenRouter ({model})"),
                endpoint: "https://openrouter.ai/api/v1/chat/completions".into(),
                model,
                api_key: Some(key),
                is_local: false,
            })
        }
        BackendKind::Anthropic => {
            let key = cfg
                .api_key
                .clone()
                .or_else(|| env_nonempty("ANTHROPIC_API_KEY"))
                .ok_or("ANTHROPIC_API_KEY is not set")?;
            let model = cfg
                .model
                .clone()
                .unwrap_or_else(|| "claude-sonnet-4-6".into());
            Ok(ResolvedBackend {
                kind: BackendKind::Anthropic,
                label: format!("Claude ({model})"),
                endpoint: "https://api.anthropic.com/v1/messages".into(),
                model,
                api_key: Some(key),
                is_local: false,
            })
        }
        BackendKind::Gemini => {
            let key = cfg
                .api_key
                .clone()
                .or_else(|| env_nonempty("GEMINI_API_KEY"))
                .or_else(|| env_nonempty("GOOGLE_API_KEY"))
                .ok_or("GEMINI_API_KEY is not set")?;
            let model = cfg
                .model
                .clone()
                .unwrap_or_else(|| "gemini-3.8-flash".into());
            Ok(ResolvedBackend {
                kind: BackendKind::Gemini,
                label: format!("Gemini ({model})"),
                endpoint: format!(
                    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                ),
                model,
                api_key: Some(key),
                is_local: false,
            })
        }
        BackendKind::ClaudeCode => {
            claude_cli::program().ok_or("Claude Code is not installed")?;
            let model = cfg.model.clone().unwrap_or_else(|| claude_cli::DEFAULT_MODEL.into());
            Ok(ResolvedBackend {
                kind: BackendKind::ClaudeCode,
                label: format!("Claude ({model})"),
                endpoint: String::new(),
                model,
                api_key: None,
                is_local: false,
            })
        }
        BackendKind::Custom => Err("--backend custom requires --endpoint <url>".into()),
        BackendKind::Auto => {
            if let Ok(local) = resolve_local(cfg) {
                return Ok(local);
            }
            if cfg.local_only {
                // read by a person in another program's card (`--rpc`): the label, not the manual
                return Err(crate::local_server::NO_MODEL.into());
            }
            if env_nonempty("OPENAI_API_KEY").is_some() {
                let mut c = cfg.clone();
                c.backend = BackendKind::OpenAi;
                return resolve_backend(&c);
            }
            if env_nonempty("ANTHROPIC_API_KEY").is_some() {
                let mut c = cfg.clone();
                c.backend = BackendKind::Anthropic;
                return resolve_backend(&c);
            }
            if env_nonempty("GEMINI_API_KEY").is_some() || env_nonempty("GOOGLE_API_KEY").is_some() {
                let mut c = cfg.clone();
                c.backend = BackendKind::Gemini;
                return resolve_backend(&c);
            }
            if env_nonempty("OPENROUTER_API_KEY").is_some() {
                let mut c = cfg.clone();
                c.backend = BackendKind::OpenRouter;
                return resolve_backend(&c);
            }
            Err("no local model server found and no API key set (start llama-server / Ollama / LM Studio, or set OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY / OPENROUTER_API_KEY)".into())
        }
    }
}

fn resolve_local(cfg: &RunConfig) -> Result<ResolvedBackend, String> {
    // Fast path (~1-2 ms): check Clippy Clappy's own managed llama-server port (8080) first so
    // `--once` never stalls waiting for closed loopback ports on Ollama/LM Studio/vLLM.
    let srv = if let Some(fast) = probe_local_server("llama.cpp", 8080) {
        fast
    } else {
        let servers = discover_local_servers();
        servers.into_iter().next().ok_or_else(|| {
            "no local model server found on 127.0.0.1 (Ollama :11434, llama.cpp :8080/:8081, LM Studio :1234, vLLM :8000)"
                .to_string()
        })?
    };
    let model = cfg
        .model
        .clone()
        .or(srv.preferred_model)
        .ok_or_else(|| format!("{} is running at {} but has no models loaded", srv.kind, srv.endpoint))?;
    let loras = probe_local_lora_names(&srv.endpoint, cfg.local_only);
    let lora_note = if loras.is_empty() {
        String::new()
    } else {
        format!(" + lora:{}", loras.join(","))
    };
    Ok(ResolvedBackend {
        kind: BackendKind::Local,
        label: format!("{} ({model}{lora_note})", srv.kind),
        endpoint: srv.endpoint,
        model,
        api_key: cfg.api_key.clone(),
        is_local: true,
    })
}

/// Resolve optional Tier-2 escalation backend (`--escalate-backend` / `--escalate-endpoint`),
/// strictly enforcing `--local-only` so non-loopback escalation is refused when local-only is set.
pub fn resolve_escalation_backend(cfg: &RunConfig) -> Result<Option<ResolvedBackend>, String> {
    if cfg.escalate_backend.is_none()
        && cfg.escalate_endpoint.is_none()
        && cfg.escalate_model.is_none()
    {
        return Ok(None);
    }
    let mut sub = cfg.clone();
    sub.backend = cfg.escalate_backend.unwrap_or_else(|| {
        if cfg.escalate_endpoint.is_some() {
            BackendKind::Custom
        } else {
            BackendKind::Auto
        }
    });
    sub.endpoint = cfg.escalate_endpoint.clone();
    sub.model = cfg.escalate_model.clone();
    sub.api_key = cfg.escalate_api_key.clone();
    resolve_backend(&sub).map(Some)
}

/// Instantiate a stateful HTTP vision+tool session.
pub fn open_http_session(
    resolved: &ResolvedBackend,
    local_only: bool,
) -> Result<Box<dyn VisionModelSession>, String> {
    match resolved.kind {
        BackendKind::Anthropic => Ok(Box::new(anthropic::AnthropicSession::new(
            resolved.clone(),
            local_only,
        ))),
        BackendKind::ClaudeCode => Ok(Box::new(claude_cli::ClaudeCliSession::new(Some(&resolved.model)))),
        BackendKind::Gemini => Ok(Box::new(gemini_http::GeminiHttpSession::new(
            resolved.clone(),
            local_only,
        ))),
        BackendKind::Local
        | BackendKind::OpenAi
        | BackendKind::OpenRouter
        | BackendKind::Custom => {
            if gui_owl::speaks_owl(&resolved.model) {
                Ok(Box::new(gui_owl::GuiOwlSession::new(
                    resolved.clone(),
                    local_only,
                )))
            } else {
                Ok(Box::new(openai_compat::OpenAiCompatSession::new(
                    resolved.clone(),
                    local_only,
                )))
            }
        }
        BackendKind::Auto => Err("internal: Auto backend must be resolved first".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_only_blocks_cloud_backends_before_io() {
        let cfg = RunConfig {
            backend: BackendKind::OpenAi,
            local_only: true,
            api_key: Some("sk-test".into()),
            ..RunConfig::default()
        };
        let err = resolve_backend(&cfg).unwrap_err();
        assert!(err.contains("--local-only"));
    }

    #[test]
    fn local_only_allows_loopback_custom_endpoint() {
        let cfg = RunConfig {
            backend: BackendKind::Custom,
            endpoint: Some("http://127.0.0.1:8080".into()),
            model: Some("GUI-Owl-1.5-8B-Instruct".into()),
            local_only: true,
            ..RunConfig::default()
        };
        let r = resolve_backend(&cfg).unwrap();
        assert!(r.is_local);
        assert_eq!(r.endpoint, "http://127.0.0.1:8080/v1/chat/completions");
    }

    #[test]
    fn model_lists_of_both_kinds_are_read() {
        let ollama = serde_json::json!({"models": [{"name": "gui-owl:4b"}, {"name": "llama3"}]});
        assert_eq!(model_names(&ollama), ["gui-owl:4b", "llama3"]);
        let openai = serde_json::json!({"data": [{"id": "GUI-Owl-1.5-4B"}]});
        assert_eq!(model_names(&openai), ["GUI-Owl-1.5-4B"]);
        assert!(model_names(&serde_json::json!({})).is_empty());
    }

    #[test]
    fn picks_gui_specialist_model_first() {
        let models = vec![
            "llama3.2:latest".into(),
            "qwen2.5-vl:7b".into(),
            "GUI-Owl-1.5-8B-Instruct-Q4_K_M".into(),
        ];
        assert_eq!(
            pick_best_vision_model(&models).as_deref(),
            Some("GUI-Owl-1.5-8B-Instruct-Q4_K_M")
        );
    }

    #[test]
    fn clean_planner_reply_strips_think_and_fences() {
        let raw = "<think>let me check</think>\n```text\nneed: save\npress \"Save\"\ndone\n```";
        assert_eq!(clean_planner_reply(raw), "need: save\npress \"Save\"\ndone");
        assert_eq!(PlanSlot::Main.clamp(4), Some(1));
        assert_eq!(PlanSlot::Split.clamp(4), Some(2));
        assert_eq!(PlanSlot::Check.clamp(4), Some(3));
        assert_eq!(PlanSlot::Check.clamp(2), Some(1));
        assert_eq!(PlanSlot::Main.clamp(1), None);
        assert_eq!(PlanSlot::Main.clamp(0), None);
    }

    #[test]
    fn escalation_respects_local_only() {
        let cfg = RunConfig {
            local_only: true,
            escalate_backend: Some(BackendKind::Anthropic),
            escalate_api_key: Some("sk-ant".into()),
            ..RunConfig::default()
        };
        assert!(resolve_escalation_backend(&cfg).unwrap_err().contains("--local-only"));

        let ok_cfg = RunConfig {
            local_only: true,
            escalate_endpoint: Some("http://127.0.0.1:8081".into()),
            escalate_model: Some("Qwen4-35B-A3B".into()),
            ..RunConfig::default()
        };
        let r = resolve_escalation_backend(&ok_cfg).unwrap().unwrap();
        assert!(r.is_local);
        assert_eq!(r.model, "Qwen4-35B-A3B");
    }
}

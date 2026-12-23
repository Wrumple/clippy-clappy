//! Core configuration, speed tiers, and model routing for Clippy Clappy.

use std::path::PathBuf;
use std::time::Duration;

/// Execution pacing tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Speed {
    /// Visible cursor glide with generous settle gap.
    Deliberate,
    /// Responsive everyday execution.
    #[default]
    Default,
    /// Minimal inter-action gap (~250-300 actions/min in batched chains).
    Fastest,
}

impl Speed {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "deliberate" | "slow" | "safe" => Some(Self::Deliberate),
            "default" | "normal" | "fast" => Some(Self::Default),
            "fastest" | "turbo" | "max" | "ludicrous" => Some(Self::Fastest),
            _ => None,
        }
    }

    pub fn step_gap(self) -> Duration {
        match self {
            Self::Deliberate => Duration::from_millis(110),
            Self::Default => Duration::from_millis(20),
            Self::Fastest => Duration::from_millis(4),
        }
    }

    pub fn glide_steps(self) -> i32 {
        match self {
            Self::Deliberate => 10,
            Self::Default => 3,
            Self::Fastest => 1,
        }
    }
}

/// Supported model backends — local OpenAI-compatible servers first, plus optional cloud APIs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    /// Auto-discover local server first (Ollama / llama.cpp / LM Studio / vLLM), then available cloud keys.
    Auto,
    /// Any local OpenAI-compatible server (Ollama, llama-server, LM Studio, vLLM, SGLang).
    Local,
    /// OpenAI API (`gpt-5.4-mini`, `gpt-5.4`, `gpt-4.1`, etc.).
    OpenAi,
    /// OpenRouter (`https://openrouter.ai/api/v1/chat/completions`).
    OpenRouter,
    /// Anthropic Claude Messages API (`claude-sonnet-4-6`, `claude-haiku-4-5`, etc.).
    Anthropic,
    /// Claude through the signed-in Claude Code program ([`crate::providers::claude_cli`]).
    ClaudeCode,
    /// Google Gemini fast HTTP API (`gemini-3.8-flash`, `gemini-2.5-flash`).
    Gemini,
    /// OpenAI-compatible custom endpoint (`--endpoint`).
    Custom,
}

impl BackendKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "local" | "ollama" | "llama" | "llamacpp" | "lmstudio" | "vllm" => Some(Self::Local),
            "openai" | "gpt" => Some(Self::OpenAi),
            "openrouter" => Some(Self::OpenRouter),
            "anthropic" | "claude" => Some(Self::Anthropic),
            "claude-code" => Some(Self::ClaudeCode),
            "gemini" | "google" => Some(Self::Gemini),
            "custom" => Some(Self::Custom),
            _ => None,
        }
    }
}

/// Runtime configuration for a Clippy Clappy session.
#[derive(Clone, Debug)]
pub struct RunConfig {
    pub backend: BackendKind,
    pub model: Option<String>,
    pub endpoint: Option<String>,
    pub api_key: Option<String>,
    /// Hard-block ALL non-loopback network traffic at the transport layer (100% local privacy).
    pub local_only: bool,
    pub speed: Speed,
    pub monitor_index: usize,
    pub max_edge: u32,
    pub jpeg_quality: u8,
    pub use_overlay: bool,
    pub dry_run: bool,
    /// Automatically attach compact UIA/OCR clickable map alongside frames so any model hits tiny targets.
    pub hybrid_grounding: bool,
    /// Try 0-ms local reflexes (open app, go to site, scroll, hotkeys) before calling any model.
    pub use_reflexes: bool,
    /// Magnetically snap predicted clicks to exact Windows UIA button/control centers (~2 ms).
    pub magnetic_snap: bool,
    /// Run 2x native-res Zoom-In Crop refinement on dense non-UIA click targets (pushes 4B into 80%+).
    pub zoom_refine: bool,
    /// Automatically start local Vulkan `llama-server` when installed and no server is running.
    pub auto_server: bool,
    /// Register Ctrl+Alt+Space global floating command bar in interactive sessions.
    pub use_composer: bool,
    /// Save & reuse local non-private playbooks under `%LOCALAPPDATA%\ClippyClappy\playbooks.json`.
    pub use_playbooks: bool,
    /// Listen through the microphone for sentences said to Clippy ([`crate::ears`]).
    pub use_voice: bool,
    /// Speak conversational replies & short action confirmations aloud (<40 ms local SAPI TTS).
    pub speak_replies: bool,
    /// Record non-private verified trajectories for offline RL / fine-tuning under `%LOCALAPPDATA%\ClippyClappy\rl-trajectories`.
    pub record_rl: bool,
    /// Optional explicit GGUF LoRA adapter passed to local `llama-server --lora`.
    pub lora: Option<PathBuf>,
    /// Use compact ~240-token planner prompt (for fine-tuned/LoRA or frontier models, cutting prefill latency).
    pub short_prompt: bool,
    /// Optional Tier-2 escalation backend for hard/stuck planner or vision turns (still respects `--local-only`).
    pub escalate_backend: Option<BackendKind>,
    pub escalate_model: Option<String>,
    pub escalate_endpoint: Option<String>,
    pub escalate_api_key: Option<String>,
    /// Ask Claude (the signed-in Claude Code program) for hard tasks, questions, and what the
    /// local model could not do. The one thing that leaves the PC beside `--local-only`.
    pub ask_claude: bool,
    /// Extra process names to mask black as private.
    pub extra_private: Vec<String>,
    /// Maximum turns per task in fast-loop mode.
    pub max_steps: usize,
    pub once: bool,
    pub initial_prompt: Option<String>,
    /// Optional explicit window handle (`--inspect-hwnd <N>`) to inspect and TLDR directly.
    pub inspect_hwnd: Option<isize>,
    /// Do the task in these windows and no other (`--window <hwnd>`, more than once for a task
    /// over several), covered or not, without the pointer. It starts in the first.
    pub windows: Vec<isize>,
    /// What the caller has picked on the screen, for "circle this" (`--rpc`: `"rect"`).
    pub pick: Option<crate::capture::Rect>,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            backend: BackendKind::Auto,
            model: None,
            endpoint: None,
            api_key: None,
            local_only: false,
            speed: Speed::Fastest,
            monitor_index: 0,
            max_edge: 960,
            jpeg_quality: 76,
            use_overlay: true,
            dry_run: false,
            hybrid_grounding: true,
            use_reflexes: true,
            magnetic_snap: true,
            zoom_refine: false,
            auto_server: true,
            use_composer: true,
            use_playbooks: true,
            use_voice: false,
            speak_replies: false,
            record_rl: std::env::var("CLIPPY_CLAPPY_RECORD_RL")
                .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes")),
            lora: std::env::var_os("CLIPPY_CLAPPY_LORA").map(PathBuf::from),
            short_prompt: false,
            escalate_backend: std::env::var("CLIPPY_CLAPPY_ESCALATE_BACKEND")
                .ok()
                .and_then(|v| BackendKind::parse(&v)),
            escalate_model: std::env::var("CLIPPY_CLAPPY_ESCALATE_MODEL")
                .ok()
                .filter(|v| !v.trim().is_empty()),
            escalate_endpoint: std::env::var("CLIPPY_CLAPPY_ESCALATE_ENDPOINT")
                .ok()
                .filter(|v| !v.trim().is_empty()),
            escalate_api_key: std::env::var("CLIPPY_CLAPPY_ESCALATE_API_KEY")
                .ok()
                .filter(|v| !v.trim().is_empty()),
            ask_claude: std::env::var("CLIPPY_CLAPPY_ASK_CLAUDE").is_ok_and(|v| matches!(v.trim(), "1" | "true" | "yes")),
            extra_private: Vec::new(),
            max_steps: 24,
            once: false,
            initial_prompt: None,
            inspect_hwnd: None,
            windows: Vec::new(),
            pick: None,
        }
    }
}

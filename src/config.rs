//! Core configuration, speed tiers, and model routing for Clippy Clappy.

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

/// Supported model backends — local servers, cloud APIs, live audio/video, and local CLIs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    /// Auto-discover local server first (Ollama / llama.cpp / LM Studio), then available cloud keys.
    Auto,
    /// Any local OpenAI-compatible server (Ollama, llama-server, LM Studio, vLLM, SGLang).
    Local,
    /// OpenAI API (`gpt-6.1-terra`, `gpt-5.4`, `gpt-4.1-mini`, etc.).
    OpenAi,
    /// OpenRouter (`https://openrouter.ai/api/v1/chat/completions`).
    OpenRouter,
    /// Anthropic Claude Messages API (`claude-sonnet-4-6`, `claude-haiku-4-5`, etc.).
    Anthropic,
    /// Google Gemini fast HTTP API (`gemini-3.8-flash`, `gemini-2.5-flash`).
    Gemini,
    /// Google Gemini Live real-time bidirectional voice + video WebSocket (`gemini-4-live`).
    GeminiLive,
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
            "gemini" | "google" => Some(Self::Gemini),
            "gemini-live" | "live" => Some(Self::GeminiLive),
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
    pub voice: bool,
    pub voice_name: String,
    pub monitor_index: usize,
    pub max_fps: u32,
    pub max_edge: u32,
    pub jpeg_quality: u8,
    pub use_overlay: bool,
    pub dry_run: bool,
    /// Automatically attach compact UIA/OCR clickable map alongside frames so any model hits tiny targets.
    pub hybrid_grounding: bool,
    /// Extra process names to mask black as private.
    pub extra_private: Vec<String>,
    /// Maximum turns per task in fast-loop mode.
    pub max_steps: usize,
    pub once: bool,
    pub initial_prompt: Option<String>,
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
            voice: true,
            voice_name: "Puck".into(),
            monitor_index: 0,
            max_fps: 3,
            max_edge: 1024,
            jpeg_quality: 72,
            use_overlay: true,
            dry_run: false,
            hybrid_grounding: true,
            extra_private: Vec::new(),
            max_steps: 24,
            once: false,
            initial_prompt: None,
        }
    }
}

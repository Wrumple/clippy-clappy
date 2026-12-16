# Clippy Clappy

Fast, model-agnostic, local-first desktop copilot written in pure Rust for Windows.

## Why it is fast

- **0-ms local reflexes:** handles single-step commands (open apps, URLs, web search, scroll, shortcuts, focus window) locally in ~10-30 ms with zero LLM call.
- **Persistent WGC + cached WIC pipeline:** keeps one D3D11 device, frame pool, staging texture, and WIC encoder warm. Pure-Rust 2x2 downscaling + zero-copy idle skipping hits ~17 ms median capture on 2880x1800 displays and 75 us when idle.
- **Direct UIA InvokePattern + OCR fallback:** `click_text` fires Windows UI Automation `Invoke()` first (~10 ms, zero cursor movement), then falls back to pixel-exact UIA center clicks and local Windows Media OCR for Qt/DirectX/OpenGL/canvas apps.
- **`wait_for` + smart settle detection:** chains multi-step workflows (`open_app` -> `wait_for` -> `click_text` -> `type` -> `keys`) in one round trip and polls WGC for screen stability instead of blind sleeps.
- **Live activity log + parallel grounding:** a 4 Hz foreground-window watcher (redacting private windows) and parallel UIA/OCR clickable map give any small local model crisp spatial context.
- **Keep-Alive PQ-TLS + SSE streaming:** reuses warm TCP/TLS sockets (`X25519MLKEM768` offered first via `rustls-graviola`) and streams SSE tokens incrementally.

## Works with any model

- **Local servers (auto-discovered first):** Ollama (`:11434`), llama.cpp / `llama-server` (`:8080`, `:8081`), LM Studio (`:1234`), vLLM / SGLang (`:8000`), or any `--endpoint`. Includes automatic `<tool_call>` / JSON fallback parsing for local VLMs.
- **Recommended 2026 local GUI models:** `GUI-Owl-1.5-8B-Instruct` / `4B-Instruct`, `Fara1.5-9B` / `4B`, `MAI-UI-8B`, `Holo2-8B` / `4B`, `Qwen3-VL-30B-A3B` / `Qwen3.5-35B-A3B`.
- **Cloud APIs:** OpenAI (`--backend openai`), Anthropic Claude (`--backend anthropic`), Google Gemini HTTP (`--backend gemini`), OpenRouter (`--backend openrouter`).

## Local-first security

- **`--local-only` hard firewall:** blocks every non-loopback host and resolved IP at the socket layer (prevents DNS rebinding).
- **Local privacy blackout:** masks password managers, Windows Credential UI, vault apps, and `--private` processes to solid black before downscaling or encoding, and refuses clicks/typing into them.
- **Zero-hook Raw Input takeover:** physical mouse move (>14 px), click, or keypress pauses execution immediately without low-level hooks that lag games; double-Esc kills the session.
- **High-stakes confirmation gate:** native Windows confirmation dialog before clicking payment, purchase, transfer, or destructive delete controls (with look-alike Cyrillic/Greek folding).
- **Game-safe:** automatically stows the overlay and refuses input when a fullscreen game or locked screen is active.

## Quick start

```powershell
# Build release binary
cargo build --release

# Inspect monitors, local servers, and API keys
.\target\release\clippy-clappy.exe --doctor

# Benchmark local capture + privacy + JPEG + UIA/OCR grounding
.\target\release\clippy-clappy.exe --benchmark

# Run 100% locally (0-ms reflexes work immediately; vision tasks use Ollama / llama-server / LM Studio)
.\target\release\clippy-clappy.exe --local-only "Open Settings and check Windows Update"

# Run against a specific local llama-server endpoint
.\target\release\clippy-clappy.exe --local-only --endpoint http://127.0.0.1:8080 --model GUI-Owl-1.5-8B-Instruct

# Run with a cloud provider
.\target\release\clippy-clappy.exe --backend openai "Highlight the search bar"
```

## License

MIT

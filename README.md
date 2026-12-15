# Clippy Clappy

Fast, model-agnostic, local-first desktop copilot written in pure Rust for Windows.

## Why it is fast

- **Persistent WGC + cached WIC pipeline:** keeps one D3D11 device, frame pool, staging texture, and WIC encoder warm. Pure-Rust 2x2 downscaling + zero-copy idle skipping keeps frame capture around 20-40 ms on 2880x1800 displays and under 1 ms when idle.
- **Parallel hybrid grounding:** runs Windows UI Automation (with local Windows Media OCR fallback for Qt/DirectX/OpenGL/canvas apps) in parallel with frame capture so any small local VLM hits exact pixel targets on the first try.
- **Batched micro-actions:** executes multi-step chains (`click_text` + `type` + `keys`) in one round trip instead of one network call per click.
- **Keep-Alive PQ-TLS transport:** reuses warm TCP/TLS sockets (`X25519MLKEM768` offered first via `rustls-graviola`) with 0 ms handshake overhead on turns 2..N, plus full-duplex RFC 6455 WebSocket for real-time voice + video.

## Works with any model

- **Local servers (auto-discovered first):** Ollama (`:11434`), llama.cpp / `llama-server` (`:8080`, `:8081`), LM Studio (`:1234`), vLLM / SGLang (`:8000`), or any `--endpoint`. Includes automatic fallback JSON tool extraction for local VLMs without native function-calling templates.
- **Cloud APIs:** OpenAI (`--backend openai`), Anthropic Claude (`--backend anthropic`), Google Gemini HTTP (`--backend gemini`), Google Gemini Live real-time voice + screen (`--backend gemini-live`), OpenRouter (`--backend openrouter`).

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

# Inspect monitors, local servers, API keys, and audio
.\target\release\clippy-clappy.exe --doctor

# Benchmark local capture + privacy + JPEG + UIA/OCR grounding
.\target\release\clippy-clappy.exe --benchmark

# Run 100% locally against Ollama / llama-server / LM Studio
.\target\release\clippy-clappy.exe --local-only "Open Settings and check Windows Update"

# Run against a specific local endpoint & model
.\target\release\clippy-clappy.exe --local-only --endpoint http://127.0.0.1:8080 --model qwen3-vl

# Run fast cloud turn-loop (Gemini / OpenAI / Claude / OpenRouter)
.\target\release\clippy-clappy.exe --backend gemini --no-voice "Highlight the search bar"

# Run real-time voice + vision session (Gemini Live)
.\target\release\clippy-clappy.exe --backend gemini-live
```

## License

MIT

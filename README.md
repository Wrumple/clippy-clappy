# Clippy Clappy

Insanely fast, model-agnostic, local-first desktop copilot written in pure Rust for Windows — purpose-tuned for **GUI-Owl-1.5-4B-Instruct** on local Vulkan GPUs (`llama-server`), and compatible with every local or cloud vision model.

## Why it beats Skydive locally

- **0-ms local reflexes:** handles single-step commands (open apps/folders, URLs, web search, scroll, window snap, zoom, shortcuts, focus) in **15-31 ms** with zero model call.
- **Native MRPO GUI-Owl-1.5 harness:** automatically speaks `GUI-Owl-1.5`'s exact RL-trained `<tools>computer_use</tools>` grammar with KV-cache prefix warmup (`cache_prompt: true`), `temperature: 0.0`, `stop: ["</tool_call>"]`, 28-px Qwen3-VL ViT patch alignment (`1008x616`), and a 2-frame sliding visual window.
- **Managed Vulkan `llama-server` auto-start:** detects `%LOCALAPPDATA%\ClippyClappy\llama\llama-server.exe` + local GGUF + `mmproj` and launches silently (`CREATE_NO_WINDOW`) with full Vulkan GPU offload (`-ngl 99 --mmproj-offload -fa on -cram 2048 --image-max-tokens 768`).
- **Magnetic UIA Snap (~2 ms) + Direct UIA InvokePattern (~10 ms):** clicks snap to exact Windows UI Automation button centers or invoke controls directly without moving the mouse, with local Windows Media OCR fallback for Qt/DirectX/OpenGL/canvas apps.
- **2x Native-Res Zoom-In Crop Refinement (<2 ms crop):** when a click lands on a dense non-UIA target (icon/SVG/canvas), crops a crisp native `560x560` patch from the already-captured WGC frame and runs a fast one-shot coordinate refinement.
- **Stuck-loop self-recovery + local playbook memory:** detects visual no-ops via WGC thumbnail diff, injects self-correction hints, and saves successful non-private workflows locally so repeat tasks finish faster.
- **Pure-Win32 `Ctrl+Alt+Space` floating command bar + mid-task steering:** zero Electron/WebView2 (<3 ms pop-up, excluded from capture via `WDA_EXCLUDEFROMCAPTURE`); type anytime while running to steer mid-task.
- **Persistent WGC + cached WIC pipeline:** ~17-25 ms median full-frame capture on 2880x1800 @ 200% DPI (75 us idle skip) with local privacy blackout before downscale or encode.

## Local-first security

- **`--local-only` hard firewall:** blocks every non-loopback host and resolved IP at the socket layer (prevents DNS rebinding).
- **Local privacy blackout:** masks password managers, Windows Credential UI, vault apps, and `--private` processes to solid black before downscaling or encoding, refuses input into them, and never records private tasks to playbooks.
- **Zero-hook Raw Input takeover:** physical mouse move (>14 px), click, or keypress pauses immediately without low-level hooks that lag games; double-Esc kills the session.
- **High-stakes confirmation gate:** native Windows confirmation dialog before clicking payment, purchase, transfer, or destructive delete controls (with look-alike Cyrillic/Greek folding).
- **Game-safe:** automatically stows the overlay and refuses input when a fullscreen game or locked screen is active.

## Quick start

```powershell
# Build release binary
cargo build --release

# Inspect monitors, Vulkan local engine, running servers, and API keys
.\target\release\clippy-clappy.exe --doctor

# Benchmark WGC capture, 560x560 native crop, idle skip, and UIA/OCR grounding
.\target\release\clippy-clappy.exe --benchmark

# Run 100% locally (auto-starts Vulkan llama-server + GUI-Owl-1.5-4B-Instruct if installed)
.\target\release\clippy-clappy.exe --local-only

# Run a single local task once
.\target\release\clippy-clappy.exe --local-only --once "Open Settings and check Windows Update"

# Start persistent background Vulkan llama-server (stays warm across runs)
.\target\release\clippy-clappy.exe --server-start
```

## License

MIT

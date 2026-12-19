# Clippy Clappy

Insanely fast, model-agnostic, local-first desktop copilot written in pure Rust for Windows — purpose-tuned for **GUI-Owl-1.5-4B-Instruct** on local Vulkan GPUs (`llama-server`), and compatible with every local or cloud vision model.

## Why it beats Skydive locally

- **0-ms local reflexes:** handles single-step commands (open apps/folders, URLs, web search, scroll, window snap, zoom, shortcuts, focus) in **15-31 ms** with zero model call.
- **Opens anything installed:** "open kicad", "open up the calculator", "open my downloads folder", "open bluetooth settings" resolve against the Start menu's own app list, come to the front, and report "not installed" instead of pretending. "open notepad and type hello" and "open youtube and search for lofi" run without the model.
- **Works the window's own controls by name:** "type alice in the name field", "check remember me", "set color to green", "open the file menu and click print", "fill in name with Bob and city with Oslo" are settled against the controls Windows lists for the window in front (fields, check boxes, lists, drop-downs, menus, buttons) in 0.1-0.8 s, step by step, with no model. Anything that names no control falls through to the tiers below.
- **Finds files by what is in them:** "find the doc that has invoice in it", "which file mentions telnyx", "find my budget spreadsheet" are answered from Windows Search in 0.1-0.3 s and shown in their folder; "open the doc that has ..." opens the best match.
- **Camera view:** "show me the camera" opens the webcam in a window; "place my name over my head" floats a label that follows your face; "play rock paper scissors" counts down, shows Clippy's throw at Shoot and reads yours from the picture (85% right on 96 hard test frames, about 3 s a read); "what am I holding?" answers from one frame. Other games are not coded one by one: "let's play simon says", "play odds and evens with me", "tell me when I smile" are planned by the model from the sentence and run from that plan. Frames go only to the model you run.
- **Native MRPO GUI-Owl-1.5 harness:** automatically speaks `GUI-Owl-1.5`'s compact RL-trained `<tools>computer_use</tools>` grammar with append-only KV-cache prefix reuse (`cache_prompt: true`), `temperature: 0.0`, `stop: ["</tool_call>"]`, 28-px Qwen3-VL ViT patch alignment (`784x476`), and a 2-frame sliding visual window.
- **Managed Vulkan `llama-server` auto-start:** detects `%LOCALAPPDATA%\ClippyClappy\llama\llama-server.exe` + local GGUF + `mmproj` and launches silently (`CREATE_NO_WINDOW`) with full Vulkan GPU offload (`-ngl 99 -fa on -ub 512 -ctk f16 -ctv f16 -cram 2048 --mmproj-offload --image-max-tokens 768 --no-ui`).
- **Pre-launch app/URL prefix:** multi-step prompts like `"Open Settings and check Windows Update"` launch the app and run `wait_for` in ~150 ms before Turn 1, skipping 2-3 model round trips.
- **Magnetic UIA Snap (~2 ms) + Direct UIA InvokePattern (~10 ms):** clicks snap to exact Windows UI Automation button centers or invoke controls directly without moving the mouse, with local Windows Media OCR fallback for Qt/DirectX/OpenGL/canvas apps.
- **Adaptive Stuck-Turn SoM + 2x Zoom-In Crop (<2 ms crop):** normal turns send clean frames (1-7 px accuracy on 1080p); if an action produces no visual change, burns numbered Set-of-Mark badges and runs a 560x560 native-res zoom refinement automatically.

## Measured local performance (Ryzen AI 9 465 / Radeon 880M Vulkan / 31.2 GB RAM)

- **0-ms local reflexes:** 15-31 ms (open apps/URLs/search/scroll/shortcuts/snap)
- **WGC + Privacy Blackout + 28-px Downscale + JPEG:** 16.9-25.2 ms median (1.9 ms 560x560 native crop, 75 us idle skip)
- **Vulkan `GUI-Owl-1.5-4B-Instruct.i1-Q4_K_M` + `mmproj-f16`:** 456.7 t/s prompt eval, 19.5 t/s decode, 940 ms KV warmup, **1.4-2.2 s** cached-frame turn / **2.8-3.8 s** fresh-frame turn, **1.0-7.1 px** click accuracy on 1080p dense UI (**2.2 px** with 2x zoom crop)
- **Stuck-loop self-recovery + local playbook memory:** detects visual no-ops via WGC thumbnail diff, injects self-correction hints, and saves successful non-private workflows locally so repeat tasks finish faster.
- **Pure-Win32 `Ctrl+Alt+Space` floating command bar + mid-task steering:** zero Electron/WebView2 (<3 ms pop-up, excluded from capture via `WDA_EXCLUDEFROMCAPTURE`); type anytime while running to steer mid-task.
- **Persistent WGC + cached WIC pipeline:** ~17-25 ms median full-frame capture on 2880x1800 @ 200% DPI (75 us idle skip) with local privacy blackout before downscale or encode.

## Local-first security

- **`--local-only` hard firewall:** blocks every non-loopback host and resolved IP at the socket layer (prevents DNS rebinding).
- **Local privacy blackout:** masks password managers, Windows Credential UI, vault apps, and `--private` processes to solid black before downscaling or encoding, refuses input into them, and never records private tasks to playbooks.
- **Zero-hook Raw Input takeover:** physical mouse move (>14 px), click, or keypress pauses immediately without low-level hooks that lag games; double-Esc kills the session.
- **High-stakes confirmation gate:** native Windows confirmation dialog before clicking payment, purchase, transfer, or destructive delete controls (with look-alike Cyrillic/Greek folding).
- **Game-safe:** automatically stows the overlay and refuses input when a fullscreen game or locked screen is active. A screen saver is closed and the task carried out (`--no-wake` refuses instead).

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

## Tests

```powershell
cargo test                          # unit tests
python tests\e2e\e2e_open.py        # 51 real "open ..." commands: the window must appear, in front
python tests\e2e\e2e_tasks.py       # typing, hotkeys, search, file search, screen saver, chat, multi-step
python tests\e2e\e2e_tasks.py --only type --repeat 10   # hunt a flaky scenario
python tests\e2e\e2e_gym.py         # 45 form tasks: fields, check boxes, lists, drop-downs, menus
python tests\e2e\e2e_gym.py --no-reflex   # the same tasks with the vision model alone
python tests\e2e\e2e_camera.py      # camera view on stand-in pictures: label, box, question, a round
python tests\e2e\e2e_camera.py --hands 96   # hand reading scored on hard frames (29 MB download, once)
python tests\e2e\e2e_camera.py --real       # 6 s of the real webcam: size, frame rate, brightness
```

`e2e_gym.py` opens its own full-screen practice form (`tests/e2e/gym.ps1`) that reports what
was typed, ticked, chosen and clicked, so a wrong click is counted and lands on nothing of
yours. Ctrl+Shift+Q closes the form.

The e2e scripts drive the real binary over `--rpc` on the real desktop (windows open and close
while they run) and need the local model server for the chat and vision scenarios.
`--exe <path>` tests another build, such as the installed one.

Notepad reopens its last session, unsaved tabs included, so the scripts start it once first,
minimize what comes back and only type into the new empty windows they open after that
(`tests/e2e/notepad_guard.py`). A run stops if one of your windows changes. `--model` adds the
one scenario the vision model steers by itself: it clicks where it likes, so run it with
nothing unsaved on screen.

## License

MIT

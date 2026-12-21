# Clippy Clappy

A desktop copilot for Windows that you type or talk to. It does what it can with no model at
all (open an app, work a window's controls by name, find a file) in a fraction of a second, and
hands the rest to a vision model you choose: one running on your own PC, or a cloud one.

<p>
  <a href="https://github.com/tutlouise/clippy-clappy/releases/latest"><img src="https://img.shields.io/github/v/release/tutlouise/clippy-clappy?style=flat-square&label=release" alt="Latest release"></a>
  <a href="https://github.com/tutlouise/clippy-clappy/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/tutlouise/clippy-clappy/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/Windows-11-60a5fa?style=flat-square" alt="Windows 11">
</p>

One 5 MB Rust program. No account, no telemetry, nothing to install beside it. With
`--local-only` no connection leaves the PC.

<p align="center">
  <img src="assets/overlay.png" width="720" alt="The status pill in its three states (Listening, Acting, Paused) and the marks Clippy Clappy draws where it is about to click or type."><br>
  <sub>What it draws on your screen while it works (<code>--render-overlay</code>). The model never sees these marks.</sub>
</p>

## What you can say

**Settled with no model**, in well under a second:

| You say | What happens |
|---|---|
| "open kicad", "open my downloads folder", "open bluetooth settings" | Looked up in the Start menu's own app list and brought to the front. An app you don't have is answered "not installed" |
| "open notepad and type hello", "open youtube and search for lofi" | Both steps, about 0.7 s |
| "type alice in the name field", "check remember me", "set color to green" | Matched against the fields, check boxes, lists, drop-downs, menus and buttons Windows lists for the window in front |
| "open the file menu and click print", "fill in name with Bob and city with Oslo" | Several steps, one at a time, each against the window as it is then |
| "find the doc that has invoice in it", "which file mentions warranty" | Answered from Windows Search (names and contents) and shown in its folder |
| "scroll down", "snap left", "new tab", "close window", "search for rust let chains" | A key, a scroll or a page |

**With a model:**

| You say | What happens |
|---|---|
| "Open Settings and check Windows Update" | The app is opened first, then the model looks at the screen and clicks step by step |
| "what does this say?", "what is on my screen?" | Answered from the front window's text and a picture |
| "show me the camera", "place my name over my head", "play rock paper scissors" | A camera window, a label that follows your face, a game it referees from the picture |
| "let's play simon says", "tell me when I smile" | The model plans the game from the sentence and the plan is run |
| (from another program) `--inspect-hwnd <n>` | A two or three sentence summary of what a terminal or coding-agent window is doing |

Press **Ctrl+Alt+Space** for the command bar. Type while a task runs to steer it. `--voice`
listens through the microphone with Windows' offline speech recognition; `--speak` reads replies
aloud.

## Clippy Clappy and clippy

[clippy](https://github.com/tutlouise/clippy) is the toolbox an AI agent drives: an MCP server
that runs apps on a hidden desktop, away from your pointer and keyboard. Clippy Clappy is the
copilot you talk to: it works on your own desktop, with your pointer and keyboard, while you
watch. Neither needs the other.

Neither is Microsoft's Clippy. This project is not affiliated with or endorsed by Microsoft.

## What it needs

- **Windows 11, x64.** Built and tested there. Windows 10 version 2004 and later has the
  screen-capture and UI Automation interfaces it uses, but is untested.
- **For anything beyond the first table, a vision model.** One of:
  - a local server it starts itself (llama.cpp with the files below),
  - a local server you already run: Ollama (port 11434), llama.cpp (8080, 8081), LM Studio
    (1234), vLLM or SGLang (8000) are found by themselves, any other with `--endpoint`,
  - a cloud model: set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` or
    `OPENROUTER_API_KEY`.
- **A graphics card with Vulkan** for the local model at the speeds below.
- File search uses the Windows Search index. The camera view needs a webcam. `--voice` needs a
  Windows speech language installed.

## Install

1. Download the zip from [Releases](https://github.com/tutlouise/clippy-clappy/releases/latest)
   and unpack it anywhere. Or build it: `git clone https://github.com/tutlouise/clippy-clappy`,
   then `cargo build --release` (the program lands in `target\release`).
2. In that folder run `.\clippy-clappy.exe --doctor`. It lists your monitors, the model
   files and servers it found, and which API keys are set.

The first table above works now: `.\clippy-clappy.exe --once "open calculator"`.

### The local model

Clippy Clappy is tuned for **GUI-Owl-1.5-4B-Instruct**, a 4B vision model trained to operate a
screen, served by llama.cpp. It does not ship or download either; you put three things in
`%LOCALAPPDATA%\ClippyClappy`:

| What | Where it goes | Size | From |
|---|---|---|---|
| llama.cpp, the Windows Vulkan x64 build (every file in its zip) | `llama\` | about 80 MB unpacked | [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) |
| `GUI-Owl-1.5-4B-Instruct.i1-Q4_K_M.gguf` | `models\` | 2.50 GB | [mradermacher/GUI-Owl-1.5-4B-Instruct-i1-GGUF](https://huggingface.co/mradermacher/GUI-Owl-1.5-4B-Instruct-i1-GGUF) |
| `GUI-Owl-1.5-4B-Instruct.mmproj-f16.gguf` (the part that sees) | `models\` | 0.84 GB | [mradermacher/GUI-Owl-1.5-4B-Instruct-GGUF](https://huggingface.co/mradermacher/GUI-Owl-1.5-4B-Instruct-GGUF) |

```powershell
$root = "$env:LOCALAPPDATA\ClippyClappy"
New-Item -ItemType Directory -Force "$root\llama", "$root\models" | Out-Null
# unpack the llama.cpp Vulkan zip into $root\llama, then:
curl.exe -L -o "$root\models\GUI-Owl-1.5-4B-Instruct.i1-Q4_K_M.gguf" https://huggingface.co/mradermacher/GUI-Owl-1.5-4B-Instruct-i1-GGUF/resolve/main/GUI-Owl-1.5-4B-Instruct.i1-Q4_K_M.gguf
curl.exe -L -o "$root\models\GUI-Owl-1.5-4B-Instruct.mmproj-f16.gguf" https://huggingface.co/mradermacher/GUI-Owl-1.5-4B-Instruct-GGUF/resolve/main/GUI-Owl-1.5-4B-Instruct.mmproj-f16.gguf
.\clippy-clappy.exe --doctor
```

The model and llama.cpp have their own licenses; read them on their pages. Other GGUF vision
models in `models\` work too (Fara 1.5, MAI-UI, Holo2, Qwen3-VL are preferred in that order
after GUI-Owl).

The server is started hidden when a task first needs it, with the whole model on the graphics
card. `--server-start` starts it ahead of time and leaves it running.

## Quick start

```powershell
# what is here: monitors, model files and servers, keys
.\clippy-clappy.exe --doctor

# stay running, fully local; Ctrl+Alt+Space opens the command bar
.\clippy-clappy.exe --local-only

# one task, then exit
.\clippy-clappy.exe --local-only --once "Open Settings and check Windows Update"

# show what it would do without clicking or typing
.\clippy-clappy.exe --dry-run --once "open calculator"

# a cloud model instead
$env:ANTHROPIC_API_KEY = "..."
.\clippy-clappy.exe --backend anthropic --model claude-sonnet-4-6

# hands-free
.\clippy-clappy.exe --local-only --voice
```

`.\clippy-clappy.exe --help` lists every option. `--rpc` speaks JSON lines on stdin and stdout,
for another program that wants to send it prompts and read what it did.

## How it works

A sentence goes down these steps and stops at the first one that can settle it:

1. **Reflexes.** Open, keys, scrolling, web search, file search, and the window's own controls
   by name. No model. Working out what the sentence means takes microseconds; the time is
   Windows opening the app or answering for the control.
2. **A text-only pick.** When the sentence names something the window lists as a control, the
   model is asked which one, with no picture.
3. **The vision loop.** A frame of the screen goes to the model, which answers with a click, a
   key or text. A click is moved onto the control Windows reports under it, or presses that
   control directly. Windows' own OCR stands in for apps that list no controls. When a click
   changes nothing, the next frame carries numbered marks and a 2x close-up of the spot.

A task that worked is kept as a short list of steps in
`%LOCALAPPDATA%\ClippyClappy\playbooks.json` and offered to the model as a hint next time
(`--no-playbooks` turns that off). Tasks that showed a private window are never kept.

## Measured

Numbers are from the changelog, where each has its test. They are from these PCs, not promises
for yours.

**Laptop: Ryzen AI 9 465, Radeon 880M (integrated, Vulkan), 31.2 GB RAM, 2880x1800 at 200%.**
GUI-Owl-1.5-4B Q4_K_M with the f16 mmproj on llama-server.

| What | Measured |
|---|---|
| A reflex ("open ...", a key, a scroll, a snap) | 15 to 31 ms |
| A command on a window's control, 45 practice-form tasks | typical 240 ms, slowest 670 ms, 45 of 45 right |
| File search by contents | 0.1 to 0.3 s |
| Screen frame: capture, private windows blacked out, downscale, JPEG | 17 to 25 ms median |
| The model, a turn on a frame it has seen | 1.4 to 2.2 s |
| The model, a turn on a new frame | 2.8 to 3.8 s |
| Model speed | 456.7 tokens/s reading, 19.5 tokens/s writing |
| Where a click lands on a dense 1080p screen | 1.0 to 7.1 px off; 2.2 px with the close-up |
| Rock paper scissors, reading the hand | 85% right on 96 hard test pictures, about 3 s a read |

**Desktop: Ryzen 7 9800X3D, 1920x1080 at 100%** (`--benchmark`, four runs).

| What | Measured |
|---|---|
| Screen frame: capture, private windows blacked out, downscale to 640x352, JPEG | 7.5 to 9.2 ms median |
| 560x560 close-up crop | 0.8 to 1.3 ms |
| A check that finds the screen unchanged | 19 to 31 µs |
| The list of controls on screen | 11 to 33 ms |

**Where it is weak.** The reflexes carry it. With them off (`--no-reflex`) the 4B model alone
gets 15 of the same 45 practice-form tasks right, and a typing task only the model could do went
wrong in 9 of 25 runs: it clicks the wrong thing. A command that names no control ("click the
red icon"), a web page, or a game is that unreliable. The camera games are tested on pictures,
not yet on a person at a webcam. A bigger or a cloud model does better and costs more.

## Safety: what it does, and where it stops

Clippy Clappy uses **your real pointer and keyboard on your real desktop**. Watch it, and take
over whenever you like:

- **Move the mouse, click or press a key** and it pauses. **Esc twice** ends the task.
- **Private windows.** Password managers (KeePass, 1Password, Bitwarden and others), the
  Windows credential prompt and any program you name with `--private` are painted black before
  a frame is scaled, encoded or sent to any model, and are never clicked or typed into.
- **`--local-only`** refuses every connection that is not to this PC, by host name and again by
  the address it resolves to. Cloud backends are refused before anything is sent.
- **It asks first** in a Windows Yes / No box, with No as the default, before a press on a
  button that reads like paying, ordering, bidding or deleting for good, and before a model
  starts a program outside a short built-in list.
- **It refuses** while the PC is locked or a full-screen game is in front, and never types into
  an open menu.
- **`--dry-run`** shows what it would do and sends no clicks or keys.

> [!WARNING]
> **It is not a sandbox.** It acts as you, and a model can be wrong or can be steered by text
> on the screen. The questions know a button by its words, in English and a few phrases of
> Spanish, German, French and Italian; a button worded another way is pressed without a
> question. With a cloud backend, pictures of your screen go to that provider: private windows
> are blacked out, everything else on the monitor is in the picture. Keep `--local-only` on
> when that matters.

The release is not code-signed, so Windows SmartScreen may warn about the download. Release zips
carry a build attestation you can check with
`gh attestation verify <zip> -R tutlouise/clippy-clappy`, or build from source.
Found a way past one of these? See [SECURITY.md](SECURITY.md).

## Build and test

```powershell
cargo build --release
cargo test                                   # unit tests, under a second, nothing on screen
cargo clippy --all-targets -- -D warnings    # the Rust linter, no relation
```

Building needs Rust; `rustup` installs the version `rust-toolchain.toml` names.

<details>
<summary><b>End-to-end tests (they take over the desktop)</b></summary>

These drive the real program over `--rpc` on the real desktop: windows open and close while
they run, and the chat and vision scenarios need the local model server. `--exe <path>` tests
another build.

```powershell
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

Notepad reopens its last session, unsaved tabs included, so the scripts start it once first,
minimize what comes back and only type into the new empty windows they open after that
(`tests/e2e/notepad_guard.py`). A run stops if one of your windows changes. `--model` adds the
one scenario the vision model steers by itself: it clicks where it likes, so run it with
nothing unsaved on screen.

</details>

[CONTRIBUTING.md](CONTRIBUTING.md) has the layout and the rules for a change.

## License

[MIT](LICENSE). The crates it is built from are listed in
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

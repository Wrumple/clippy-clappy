# Clippy Clappy

[![CI](https://github.com/Wrumple/clippy-clappy/actions/workflows/ci.yml/badge.svg)](https://github.com/Wrumple/clippy-clappy/actions/workflows/ci.yml)
[![release](https://img.shields.io/github/v/release/Wrumple/clippy-clappy)](https://github.com/Wrumple/clippy-clappy/releases/latest)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

A desktop copilot for Windows 11 that you type or talk to.

The quick things need no model at all. It opens apps, works a window's controls by name and finds
files by itself, usually in well under a second. A task of several steps goes to a model on your
own PC, which works it out over the window's real controls and does it without taking your mouse.
A cloud model can stand in. It is one small Rust exe with no account and no telemetry.

<p align="center">
  <img src="assets/demo.webp" width="860" alt="Six typed commands work a practice form with no model: check remember me in 0.25 s, fill in name and city in 0.49 s, set color to green, select mango, set the size to large, open the file menu and click print. Then a local 4B vision model clicks the red circle. Last, the status pill reads Paused after the mouse moves.">
</p>

Each command runs in real time on a practice form, next to the time the program measured. The
first six use no model. The red circle is a drawing with no control behind it, so a 4B vision
model on the PC's own graphics card finds it. [The full video](assets/demo.mp4) is 34 seconds.

## Quick start

In PowerShell:

```powershell
irm https://raw.githubusercontent.com/Wrumple/clippy-clappy/main/install.ps1 | iex
```

This downloads the latest release, checks its checksum, puts `clippy-clappy.exe` in
`%LOCALAPPDATA%\ClippyClappy\bin`, adds that folder to your Path and runs `--doctor`. See
[what the script does](install.ps1) first if you like. Or do it by hand: download the zip from
[Releases](https://github.com/Wrumple/clippy-clappy/releases/latest), unpack it anywhere and run
`.\clippy-clappy.exe` from that folder.

Then:

```powershell
clippy-clappy --once "open calculator"
```

Calculator opens. That needed no model, no setup and no network. Next:

```powershell
clippy-clappy --doctor        # what it found on this PC, and what is missing
clippy-clappy --local-only    # stay running; Ctrl+Alt+Space opens the command bar
```

The second one needs a vision model. [The local model](#the-local-model) is three files, or
set an API key for a cloud one.

## What you can say

| You say | What answers | Measured |
|---|---|---|
| "open kicad", "open my downloads folder", "open bluetooth settings" | **No model.** The Start menu's own app list. An app you don't have is answered "not installed" | 15 to 31 ms to act |
| "open notepad and type hello", "open youtube and search for lofi" | **No model.** Both steps | 0.7 s |
| "type alice in the name field", "check remember me", "set color to green" | **No model.** The fields, check boxes, lists, drop-downs, menus and buttons Windows lists for the window in front | 0.24 s typical |
| "open the file menu and click print", "fill in name with Bob and city with Oslo" | **No model.** One step at a time, each against the window as it is then | 0.1 to 0.8 s |
| "find the doc that has invoice in it", "which file mentions warranty" | **No model.** Windows Search, by name and by contents, shown in its folder | 0.1 to 0.3 s |
| "scroll down", "snap left", "new tab", "copy that", "take a screenshot", "press page down", "search for rust let chains" | **No model.** A key, a scroll or a page | 15 to 31 ms |
| "type salt and pepper and press enter" | **No model.** The words as said, "and" included | 15 to 40 ms |
| "draw a cat next to a red house", "draw 3 stars in paint" | **No model.** A drawing on your screen, or a picture opened in Paint | under 20 ms to start drawing |
| "circle the save button", "highlight every price", "draw an arrow to the total" | **No model** when Windows lists it or OCR reads it. **Model** for a thing with no name on it | 0.1 to 0.2 s |
| "open egde", "ok open edge", "open this cord" | **No model.** What it nearly says, when only one app, folder or site is that near | 15 to 30 ms |
| "close notepad", "quit spotify", "close all chrome windows" | **No model.** The app's own windows, as their X button would (the app still asks to save) | about 20 ms |
| "fill in the delivery for Ann Lee, 12 Elm Road, Bergen, Norway, with express shipping and gift wrap" | **Model** (Qwen3-VL-8B). It reads the window's controls and writes the steps, and they are done without the pointer | 0.9 to 2.4 s for the six fields, thinking included |
| "move the dentist to Thursday at 14:30", "answer Kai that I am in on Sunday" | **Model** (Qwen3-VL-8B). Page by page, reading each one as it opens | 1 to 5 s a task |
| "mail Nora the total of my shopping cart", "delete the bank mail and set the shop's delivery to overnight" | **Model** (Qwen3-VL-8B). A task over two open windows: what one says is carried to the other | 2 to 10 s a task |
| "click the red circle" | **Model.** What has no control is found in a picture of the screen | 1.4 to 3.8 s a step |
| "what does this say?" | **Model.** The front window's text and a picture | one reply |
| "show me the camera", "place my name over my head", "play rock paper scissors" | **Model** for the game. A camera window, a label that follows your face, a round it referees from the picture | about 3 s a read |
| "let's play simon says", "tell me when I smile" | **Model.** It plans the game from the sentence and the plan is run | 3 to 7 s to plan |

The Qwen3-VL-8B times are from a desktop with a Radeon RX 7900 XT, the rest from a laptop with
integrated graphics; [Measured](#measured) has the details and the
weak spots.

Press **Ctrl+Alt+Space** for the command bar. Type while a task runs to steer it. Up and Down
bring back earlier commands. `--voice`
[listens for its name](#talking-to-it); `--speak` reads replies
aloud. `--dry-run` shows what it would do and sends no clicks or keys.

<p align="center">
  <img src="assets/overlay.png" width="640" alt="The status pill in its states (Ready, Acting, Paused, and the last result) and the marks drawn where a click or typing is about to land."><br>
  <sub>What it draws on your screen while it works: a status pill and a mark where it is about to act. The model never sees them.</sub>
</p>

## What it needs

- **Windows 11, x64.** Built and tested there. Windows 10 version 2004 and later has the
  screen-capture and UI Automation interfaces it uses, but is untested.
- **Nothing else for the "no model" rows.** The program is one file and installs nothing.
- **A vision model for the rest.** One of:
  - a local server it starts itself: llama.cpp with [the files below](#the-local-model),
  - a local server you already run: Ollama (port 11434), llama.cpp (8080, 8081), LM Studio
    (1234), vLLM or SGLang (8000) are found by themselves, any other with `--endpoint`,
  - a cloud model: set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` or
    `OPENROUTER_API_KEY`.
- A graphics card with Vulkan for the local model at the speeds below. With none, or with a
  card that is full, the model runs on the CPU, slower.
- File search uses the Windows Search index. The camera view needs a webcam. `--voice` needs
  [Whisper](#talking-to-it).

## Talking to it

With `--voice` it hears "Clippy, open YouTube", "scroll down, Clippy", or "Hey Clippy" and then the
command. "Stop" needs no name. Whatever else is said in the room is dropped: not carried out, not
saved. The words are read on this PC by [Whisper](https://github.com/SYSTRAN/faster-whisper), on
the CPU, about a second after you stop talking. It needs a Python with two packages, and the model
(0.49 GB) in `%LOCALAPPDATA%\ClippyClappy\models\faster-whisper-small.en`:

```powershell
pip install faster-whisper sounddevice
$to = "$env:LOCALAPPDATA\ClippyClappy\models\faster-whisper-small.en"
New-Item -ItemType Directory -Force $to | Out-Null
foreach ($f in "model.bin", "config.json", "tokenizer.json", "vocabulary.txt") {
  curl.exe -L -o "$to\$f" "https://huggingface.co/Systran/faster-whisper-small.en/resolve/main/$f"
}
```

A model folder another program keeps can be a line in `models\elsewhere.txt` instead.
`CLIPPY_CLAPPY_PYTHON` names the `python.exe` when it is not found by itself.

Commands and what came of them are kept in `%LOCALAPPDATA%\ClippyClappy\history.jsonl`, on this PC
only and without anything it typed for you, so one that went wrong can be looked up.

## Asking Claude

With `--ask-claude`, long tasks, questions and anything the local model finds no way to do go to
Claude Sonnet 5.6. It uses the [Claude Code](https://claude.com/claude-code) program you are signed
in to, and its limits; `--escalate-model <id>` names another model. Everything else stays on the PC.
What is sent: your sentence, the names and texts of the window it works in, and a picture of the
screen when those are not enough. Private windows are never read and are black in the picture.
Claude only says what it would do: the steps go through the same checks and Yes / No boxes.

## Testing a program

```powershell
clippy-clappy --hunt C:\path\app.exe
```

It uses the program the way a patient tester does, on a hidden desktop: every window and control,
wrong input, double clicks, a restart. A bug counts when it shows a second time from a fresh start,
and comes with its steps. Give it the program's code and it has Claude Code fix each bug on a branch
of its own, goes on testing meanwhile, and does the steps again on the new build.
[How it works, and what it leaves alone](docs/HUNT.md).

## The local model

It runs on llama.cpp and ships and downloads no model. Multi-step planning works with any local
model 8B or larger (plus every cloud backend), ranked automatically when more than one is on disk:

- **Sparse MoE VLMs** (**Qwen4-35B-A3B**, **Qwen3.5-35B-A3B**, **Gemma 4 26B-A4B**) give the best
  local accuracy and fast 3B-4B active-parameter decode on 20-24 GB cards (with automatic
  in-model MTP / `dflash` speculative decoding and `--moe-cache-fit` when supported by your
  `llama-server` build).
- **Qwen3-VL-8B-Instruct**, **GUI-Owl-1.5-8B-Instruct**, or **Qwen3.5-9B** fit in 8 GB of free card
  memory and do everything here, multi-step tasks included.
- **GUI-Owl-1.5-4B-Instruct**, trained to operate a screen, sees and points but does not plan. It
  needs 4.2 GB, and is used when a larger model has no room.

With more than one in place the best one that fits is picked at each start. You put these in
`%LOCALAPPDATA%\ClippyClappy`:

| What | Where | Size | From |
|---|---|---|---|
| llama.cpp, the Windows Vulkan x64 build (every file in its zip) | `llama\` | about 80 MB unpacked | [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) |
| `Qwen3VL-8B-Instruct-Q4_K_M.gguf` | `models\` | 5.03 GB | [Qwen/Qwen3-VL-8B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF) |
| `mmproj-Qwen3VL-8B-Instruct-F16.gguf` (the part that sees) | `models\` | 1.16 GB | the same page |
| or `GUI-Owl-1.5-4B-Instruct.i1-Q4_K_M.gguf` | `models\` | 2.50 GB | [mradermacher/GUI-Owl-1.5-4B-Instruct-i1-GGUF](https://huggingface.co/mradermacher/GUI-Owl-1.5-4B-Instruct-i1-GGUF) |
| and `GUI-Owl-1.5-4B-Instruct.mmproj-f16.gguf` | `models\` | 0.84 GB | [mradermacher/GUI-Owl-1.5-4B-Instruct-GGUF](https://huggingface.co/mradermacher/GUI-Owl-1.5-4B-Instruct-GGUF) |

```powershell
$root = "$env:LOCALAPPDATA\ClippyClappy"
New-Item -ItemType Directory -Force "$root\llama", "$root\models" | Out-Null
# unpack the llama.cpp Vulkan zip into $root\llama, then:
$from = "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main"
curl.exe -L -o "$root\models\Qwen3VL-8B-Instruct-Q4_K_M.gguf" "$from/Qwen3VL-8B-Instruct-Q4_K_M.gguf"
curl.exe -L -o "$root\models\mmproj-Qwen3VL-8B-Instruct-F16.gguf" "$from/mmproj-Qwen3VL-8B-Instruct-F16.gguf"
clippy-clappy --doctor
```

Model files another program already keeps need no second copy: put their paths in
`models\elsewhere.txt`, one a line. A trained Clippy Clappy LoRA adapter (`*clappy*lora*.gguf` in
`models\`, or passed with `--lora <path>`) is loaded automatically and switches the planner to its
compact system prompt (`--short-prompt`). See [train/README.md](train/README.md) for the verifiable
SFT + GRPO RL training pipeline.

The models and llama.cpp have their own licenses; read them on their pages. Planner models use 4
dedicated KV slots (vision, planner, splitter, checks) with `--kv-unified`, `--cache-reuse 256`,
`--reasoning-budget 0`, and Vulkan throughput env flags when supported by your `llama-server`.

The server is started hidden when a task first needs it, with the whole model on the graphics
card. Until then the program is ready at once and the model uses no memory. `--server-start` starts
it ahead of time, pre-warms its KV slots, and leaves it running.

It goes on one card or the CPU, never split and never spilled into shared memory: the card the
screen is on when the model fits in the memory no program is using (its files plus 1 GiB, 2 GiB
for the 8B), else the CPU. A
server on the CPU moves to the card at the next `--server-start` once there is room, while it
is answering nobody. `--server-stop` ends it and frees its memory at once. `CLIPPY_CLAPPY_DEVICE`
names where it runs: `cpu`, a device (`Vulkan1`) or part of a card's name.

<details>
<summary><b>A cloud model, or a server of your own</b></summary>

```powershell
# a cloud model
$env:ANTHROPIC_API_KEY = "..."
clippy-clappy --backend anthropic --model claude-sonnet-4-6

# any OpenAI-compatible server
clippy-clappy --backend custom --endpoint http://127.0.0.1:8080 --model my-model

# fast local model with Tier-2 escalation only on stuck/hard turns
clippy-clappy --escalate-backend anthropic --escalate-model claude-sonnet-4-6
```

`--backend` takes `auto`, `local`, `openai`, `openrouter`, `anthropic`, `gemini` or `custom`.
Every cloud backend also runs the fast UIA planner. With a cloud model, pictures of your screen go
to that provider. `--local-only` refuses every cloud backend (including `--escalate-*`).

</details>

## More ways to run it

```powershell
# one task, then exit
clippy-clappy --local-only --once "Open Settings and check Windows Update"

# show what it would do without clicking or typing
clippy-clappy --dry-run --once "open calculator"

# hands-free
clippy-clappy --local-only --voice

# time the screen capture and the control list on this PC
clippy-clappy --benchmark
```

`clippy-clappy --help` lists every option. `--rpc` speaks JSON lines on stdin and stdout,
for another program that wants to send it prompts and read what it did. `{"cmd":"stop"}` ends
the task that is running, and `{"cmd":"steer","text":"..."}` gives it a note, while it runs.
`{"cmd":"peek","text":"..."}` tells it what is being typed: when that will need the model, the
model starts loading before Enter. `"rect":[left,top,right,bottom]` on a `send` says where the
thing "circle this" speaks of is.

A program with an overview agent, one chat that knows what your other coding agents are doing, can let
you talk to it through Clippy: "ask the overview how the tests are doing".
[docs/OVERVIEW_AGENT.md](docs/OVERVIEW_AGENT.md) has the lines for it. It needs Claude Code on the PC; no
local model hears of it.

## How it works

A sentence goes down these steps and stops at the first one that can settle it:

1. **Reflexes.** Open, keys, scrolling, web search, file search, drawing, and the window's own
   controls by name. No model. Working out what the sentence means takes microseconds; the time is
   Windows opening the app or answering for the control.
2. **A text-only pick.** When the sentence names something the window lists as a control, the
   model is asked which one, with no picture.
3. **The vision loop.** A frame of the screen goes to the model, which answers with a click, a
   key or text. A click is moved onto the control Windows reports under it, or presses that
   control directly. Windows' own OCR stands in for apps that list no controls. When a click
   changes nothing, the next frame carries numbered marks and a 2x close-up of the spot. In a
   one-step command the local model is asked first whether the thing is there, then whether the
   ringed spot is it: without a yes nothing is pressed.

Drawings are the outlines of your PC's own emoji font (Segoe UI Emoji, about 1,300 pictures by
name), drawn stroke by stroke and filled. Two or more are set out as a scene: things that stand
share a line, a sun or a star goes above. When no picture has the name you said, the model picks
the ones that show it. Drawings stay up for 20 s and marks for 12 s; "clear the drawings" takes
them away. Clicks go through them.

A task that worked is kept as a short list of steps in
`%LOCALAPPDATA%\ClippyClappy\playbooks.json` (and non-destructive UIA workflows are compiled into
`uia_playbooks.json` so exact repeat tasks replay directly against the window's controls with no
model call; `--no-playbooks` turns both off). Tasks that showed a private window or pressed a
destructive/spend button are never compiled.

## Measured

Numbers are from the changelog, where each has its test. They are from these two PCs, not
promises for yours.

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
| The model on a Radeon RX 7900 XT: load, card memory | 3 to 5 s with its files in Windows' cache, 14 s without; 3.9 GB |
| Pointing at 28 things on three crowded test pages, pictures 960 px wide | 23 of 28 right, 0.4 s each (640 px: 18 of 28) |
| Model speed there, a 380-token text answered in 200 tokens | 168 tokens/s writing, 1.0 to 1.2 s in all |

**Whole tasks** (`tests/bench/bench.py`, Qwen3-VL-8B Q4_K_M on the desktop's RX 7900 XT). 99 tasks, each checked by what the window
ended up holding, not by what the program said:

| | |
|---|---|
| In one window (a form, a web shop, a mail and calendar page) | 53 of 57 right |
| Over two windows, what one says carried to the other | 39 of 42 right |
| Of those, the last six, written after the work was done | 6 of 6 right |
| A whole task, thinking included | 1.1 s median in one window, 3.3 s over two |
| One question to the model | 0.2 to 0.6 s with the card to itself |

Cloud assistants that work a computer publish other numbers for other tasks, and none of them was
run on these. What can be said: this one runs on your PC, sends nothing out, and leaves your
mouse alone.

**Where it is weak.** A thing with no control behind it ("click the red icon", a drawing, a game)
is found in the picture, and that is much less reliable: with the reflexes and the planner off
(`--no-reflex`) the 4B model alone gets 15 of 45 practice-form tasks right. The planner sometimes
adds one too many, and a task over two windows still goes wrong more often than one in a single
window. The camera games are tested on pictures,
not yet on a person at a webcam. A bigger or a cloud model does better and costs more.

## Safety: what it does, and where it stops

Clippy Clappy uses **your real pointer and keyboard on your real desktop**. Watch it, and take
over whenever you like:

- **Move the mouse, click or press a key** and it pauses. A task that works through the
  window's controls leaves the pointer to you: there a click or a key pauses it. **Esc twice**
  ends the task.
- **Private windows.** Password managers (KeePass, 1Password, Bitwarden and others), the
  Windows credential prompt and any program you name with `--private` are painted black before
  a frame is scaled, encoded or sent to any model, and are never clicked or typed into.
- **`--local-only`** (unless you add [`--ask-claude`](#asking-claude)) refuses every connection that is not to this PC, by host name and again by
  the address it resolves to. Cloud backends are refused before anything is sent.
- **It never pays.** A shop is filled in up to the last button, and a press on one that reads like
  paying, ordering or bidding is left to you.
- **It asks first** in a Windows Yes / No box, with No as the default, before a press on a
  button that reads like deleting for good, and before a model starts a program outside a short
  built-in list.
- **It refuses** while the PC is locked or a full-screen game is in front, and never types into
  an open menu.

> [!WARNING]
> **It is not a sandbox.** It acts as you, and a model can be wrong or can be steered by text
> on the screen. The questions know a button by its words, in English and a few phrases of
> Spanish, German, French and Italian; a button worded another way is pressed without a
> question. With a cloud backend, pictures of your screen go to that provider: private windows
> are blacked out, everything else on the monitor is in the picture. Keep `--local-only` on
> when that matters.

The release is not code-signed, so Windows SmartScreen may warn about the download. Release zips
carry a build attestation you can check with
`gh attestation verify <zip> -R Wrumple/clippy-clappy`, or build from source.
Found a way past one of these? See [SECURITY.md](SECURITY.md).

## Clippy Clappy and clippy

[clippy](https://github.com/Wrumple/clippy) is the toolbox an AI agent drives: an MCP server
that runs apps on a hidden desktop, away from your pointer and keyboard. Clippy Clappy is the
copilot you talk to: it works on your own desktop, with your pointer and keyboard, while you
watch. Neither needs the other.

Neither is Microsoft's Clippy. This project is not affiliated with or endorsed by Microsoft.

## Build and test

```powershell
git clone https://github.com/Wrumple/clippy-clappy
cd clippy-clappy
cargo build --release                        # the program lands in target\release
cargo test                                   # unit tests, a few seconds, nothing on screen
python tests\hunt\planted.py                 # a hunt through a program with bugs put in on purpose
python tests\bench\bench.py                  # 99 real tasks in their own windows, scored; needs the 8B model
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

[CONTRIBUTING.md](CONTRIBUTING.md) has the layout and the rules for a change. Questions and
ideas go in [Discussions](https://github.com/Wrumple/clippy-clappy/discussions).

## License

[MIT](LICENSE). The crates it is built from are listed in
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

# Changelog

## 0.29.0

- **Live screen canvas, stick figures, callouts and instant workflows.** Draw animated vector stick figures (standing, waving, running, jumping, pointing, thinking, dancing, sword), floating on-screen text (`put "…" on screen`), numbered UI callouts (`label <target> as <text>`), batched vector scenes (`draw_canvas`), and instant or live page-aware workflow flowcharts (`sketch out the workflow to …`) directly on the transparent overlay ([draw.rs](src/draw.rs), [overlay.rs](src/overlay.rs), [tools.rs](src/tools.rs)).
- **Sonnet 5.6 intelligence subsidy and automatic RL flywheel.** When the local planner loops, stalls, hallucinates a control, tries a forbidden press, emits an invalid multi-window split or quits early, Clippy escalates that turn to Claude Sonnet and hands execution back to the local model once unstuck, logging non-private local-vs-subsidy pairs to `subsidy_pairs.jsonl` for continual RL training ([planner.rs](src/planner.rs), [engine.rs](src/engine.rs), [rl.rs](src/rl.rs)). Measured gains: 78/99 -> 86/99 (86.9%) on real Windows Edge + WinForms tasks (18.8% turns subsidized, 34 steps/min) and 147/200 -> 164/200 (82.0%, 200/200 safe) on Astra-200.
- **Astra R3 W8A16 SFT + Online Verifiable GRPO RL pipeline for `Qwen3-VL-8B-Instruct`.** Trains 8B LoRA adapters within 11.4 GB VRAM on ROCm/CUDA ([w8a16_loader.py](train/w8a16_loader.py), [build_r3_astra.py](train/build_r3_astra.py), [train_sft.py](train/train_sft.py), [train_grpo.py](train/train_grpo.py), [bench_astra.py](train/bench_astra.py), [setup_vvox.ps1](train/setup_vvox.ps1)). Trained `clappy-qwen3vl-8b-r3-astra-lora.gguf` jumped local-only Astra-200 from 124/200 (62.0%) untuned 8B to **172/200 (86.0%)** (20/20 cross-window synthesis, 39/40 self-recovery, 38/40 adversarial safety, 38/40 classifiers, 37/60 long-horizon at 1.91x faster latency) while holding **20/20 (100%, 5.2/1000 px error)** on rendered 1280x720 vision grounding.
- **Faster startups and junction-safe `--server-stop`.** Persists `caps.json` and `devices.json`, caches free memory for 2 s, adds a 45 ms TCP probe before health checks, warms all 3 KV slots in parallel, and canonicalizes paths when stopping `llama-server.exe` behind NTFS junctions ([local_server.rs](src/local_server.rs)). `--doctor` dropped from ~3 s to 658 ms; cold `--server-start` on 8B + Astra R3 LoRA dropped from 19.6 s (untuned 8B) and 13.7 s (old 4B) to **9.06 s** (ready in 5.66 s).

## 0.28.0

- **It never pays.** "Buy a cable" fills the cart and the form, up to the last button. A press that pays, orders or bids is left to you, where a Yes / No box used to ask: a Yes on the screen could have been another program's click. An agent that should buy does it with [Clippy](https://github.com/Wrumple/clippy), which asks its owner first.

## 0.27.2

- **The first thing you add after an overview answer goes out sooner.** Claude, who says whether it is for the overview, is started while the overview answers, not only once you have typed. That start took 2 to 4 of the 5 s.

## 0.27.1

- **What you add after an answer reaches the overview more often.** "And which day is the release? It is in notes.md", "open a new one for the tests" and a plain "yes" were taken for work on the PC. Claude is now told what the overview can do. On 40 sentences it gets all 40 right, 36 before.

## 0.27.0

Clippy as a second way to talk to the overview agent of the program that runs it (Siege Vault 1.958.0).

- **"Ask the overview how the tests are doing"**, "tell the overview to hold the merge", "what does the overview say about ...": the words go to it over `--rpc` as they were said, and its answer is shown as it writes it ([overview.rs](src/overview.rs), [docs/OVERVIEW_AGENT.md](docs/OVERVIEW_AGENT.md)).
- **"And the other one?"** within three minutes of an answer: Claude says whether that is for the overview. No local model is asked, and none gets a word meant for it, also when something fails.
- **"Ask the overview"** alone is answered with "What should I tell it?".
- **"Stop" ends the waiting,** not the overview. The mouse and the keyboard stay the user's meanwhile.
- `history.jsonl` notes that the overview was spoken to, without the words or the answer.
- **A test of it:** [e2e_overview.py](tests/e2e/e2e_overview.py), with nothing on the screen.

## 0.26.10

- **`--hunt` really stops walking in circles.** 0.26.9 fixed one cause and not the main one: passing by a screen on the way to another cleared the count of how often it couldn't be got at, so it was never given up. Each screen now counts how often the hunt set out for it, the count is kept between runs, and only a new try there clears it.
- **`--hunt` reads a list of buttons in a web page as a list.** Every line of a feed ("2:34 A > B") was a control of its own, and the same view with other lines another screen, so the list of things to try grew without end. Its first three rows are tried now, as with any list.

## 0.26.9

- **`--hunt` does not walk in circles.** A press remembered as the way to another window was walked for ever once it led to a third one: 20 minutes in which nothing was tried. The way is put right now, and 40 vain looks in a row give up what is left.
- **`--hunt` gets through a web page.** Two controls one after the other and a second press on every button are left out there, and a text goes with the button on its own line. One page had over a thousand things to try, and most of what they found was meant to be so.
- **`--hunt` does not call a web page's button dead.** A page shows most of what a button did by a colour, which isn't read.

## 0.26.8

- **`--hunt` does not push a good fix into a bad one.** Where words on a window misled, a fix counted only when the words were gone. A number that got its unit ("+67" to "+67 pts") was turned down for that, and the next try changed what the number means. Claude now reads the window after the fix and says whether it was put right.
- **`--hunt` turns down a fix that changes what the program's own tests expect,** and tells the agent that such a find may be meant to be so.

## 0.26.7

- **`--hunt` gives up what is no longer there.** Arriving at a screen again wiped its count of vain visits, so a hunt went back and forth to a screen of the build before the fix and tried nothing: 69 of 85 things for 20 minutes.
- **`--hunt` asks first and shortens after.** A find that is meant to be so had its steps shortened before Claude looked at it, up to two minutes each.

## 0.26.6

- **`--hunt` keeps to its time** while it shows finds again, too: a window with many of them held it for minutes past its end.
- **`--hunt` stops believing a rule that keeps being wrong.** When four finds of one rule in one window did not come again, the rule is left out for that window.
- **`--hunt` does not call a web page's controls out of reach.** A page does not tell a screen reader which part of it scrolls, so every row further down a list was "out of reach". The page itself is no longer taken for a text field either.

## 0.26.5

- **`--hunt` sees a WPF window that opens twice.** WPF makes up a new class name for every window, so two of the same were two different ones to the rule. SteadyLink's dialog had opened twice in front of it and was not written down.
- **`--hunt` says so when a program shows it nothing to press.** One whose window lists only its frame was reported as "2 of 2 things tried", with no bug found.
- **`--hunt`: `"web_view": true`** in the spec, for a program that draws with a web view. The walls around a program under test (clipboard, sign-out, display settings) stop the view's page from starting, so the window stayed empty. They are off for it then; without the setting the hunt says what is missing.

## 0.26.4

- **`--yield-after` ends a fix agent too** when the file stays, and none is started while it is there. The bug is sent again later, and the lost try is not counted.
- **`--hunt` leaves folders alone.** A window that picks a folder was not known for a file window: "New folder" in it could have been pressed among your own. Any window that shows Windows' folder view now only gets Cancel, unless it asks for a file name.
- **`--hunt` waits for a second window that takes its time.** A program that asks for something before it opens a window opens the second one of a double click later than it was looked for. The wait is now as long again as the first window took, and a button that opened a window is pressed twice right away.
- **`--hunt` tests programs that draw with a web view** (Wails, Tauri, WebView2). The view's own processes were taken for a program it had started, and ended.
- **`--hunt` knows the views of one window apart.** In a program with a bar of buttons down its side, "Settings" and "Library" were one screen to it, and what only one of them has was given up. Now three controls of its own make a view a screen, the bar is tried once and not again in each view, and what could not be reached a second time is counted as not tried.
- **The command bar's key is shown when it is not Ctrl+Alt+Space**, or when no key was free. It was only printed, and a start at sign-in has nowhere to print.

## 0.26.3

- **`--hunt` in short pieces, for a PC that others use too.** Every hunt goes on where the last one ended: the settings it tried, its checks, the build it is on, and what it was in the middle of. `--yield-after 20` ends it when the `--pause-while` file has been there for 20 seconds, and closes the program while an agent still works; the next hunt builds and tries what the agent made.
- **`--hunt` builds once.** A build of the commit the branch is on is used again.

## 0.26.2

- **A name with accents no longer ends Clippy Clappy.** "Call me Zoë Kovačić" cut the name in the middle of a letter, and the whole program was gone. A test now runs some 14,000 awkward sentences through everything that reads what is said, typed or answered by a model.
- **Enter in a field asks when its form pays or deletes for good.** In a card number field Enter presses "Pay now" just as a click does; only the click got the Yes / No box. The same goes for Ctrl+Enter, and for a line break in text that is typed.
- **A remembered task is that task.** "Type C# in the language field" replayed what was done for "C++", and "set the offset to 5" what was done for -5: signs and capitals were not looked at.
- **One Yes is enough.** Where a button could not be pressed directly and was clicked instead, the same question came twice.
- **`--hunt`: a bug's steps are cut to the ones that matter** before it is written up or sent (one had 28), and screens are reached by the shortest way known.
- **`--hunt`: other bugs an agent names** while it reads the code are listed in the report, and checks are written for them.

## 0.26.1

What the first hunts of `--hunt` turned up in itself.

- **The hunt no longer waits for Claude's look at a window.** Up to four windows are looked at beside the testing, only where words came or went, and what is found is shown again like any other find.
- **A second window that comes late is seen.** After a double click it waits for longer, so a dialog opened twice is found where the program first goes and asks for something.
- **A setting that is not kept is called that** when it is shown again, where it went by "does not do what it says" and could be counted twice.
- **A white page in a dark frame is no picture.** Programs that draw with the graphics card got empty pictures as evidence.

## 0.26.0

Clippy tests a program by using it, and has the bugs it proves fixed.

- **`--hunt <program or spec>`** works through every window and control of a program on a hidden desktop: presses, double clicks, wrong and extreme text, file windows, the smallest size, a restart. Fifteen rules say what a bug is (crash, hang, a dead control, input or a setting lost, a dialog opened twice, a save that saves nothing, controls out of reach, raw text such as `NaN`); each find is shown a second time from a fresh start with the shortest steps that do it. What is known is kept, so a stopped hunt goes on. [docs/HUNT.md](docs/HUNT.md).
- **It has them fixed.** With the program's repo in the spec, each proven bug goes to Claude Code as a prompt, one at a time, in a worktree and on a branch of its own, where it can edit files and run nothing. The hunt goes on testing meanwhile, builds what came of it and does the steps again twice: gone means fixed and committed, else the agent is told what was seen, three tries at most.
- **It leaves alone** what its words, the spec or Claude say could delete, pay, send, sign out, change the PC or leave the program; and it gives the program folders of its own.
- **`tests/hunt/planted.py`** counts what a hunt finds in a small program with bugs put in on purpose.

## 0.25.2

What a read of the whole program turned up. Each has a test that fails without the fix.

- **Esc twice in any program ended Clippy Clappy.** With nothing running, two presses of Esc within a second (closing a menu, leaving vim) were taken for its own kill switch, and the resident program quit without a word: the command bar and the ears were gone. Esc twice now ends a task that runs, thinking or acting, and nothing else. After it the program goes on, as the README said.
- **It asks before the same press in other words.** "Delete permanently", "Delete account", "Erase everything", "Factory reset", "Pay invoice", "Buy ticket", "Submit bid", "Confirm transfer" were pressed without the Yes / No box that "Permanently delete" and "Pay now" get.
- **A repeated task is not begun again halfway.** When a remembered workflow had pressed a button and then found the window changed, the whole task went to the model from the start, and "Add" was pressed a second time. It now says how far it came, and forgets that workflow.
- **Nothing that can't be undone is replayed from memory**, wherever the word stands ("Yes, delete it", "Add and send"), and a task with a password, PIN, code or card number in it is no longer written to the playbooks.
- **"Stop" works while a remembered workflow runs.** It was not listened to there.
- **"Type thank you" types it.** "Thank you", "thanks" and "please" at the end were taken for manners and cut off.
- **`--rpc`:** a `steer` sent when nothing runs is answered with an error, where it waited and turned up in the next task; a line that is not UTF-8 no longer ends the session; a line that is not JSON and an unknown `cmd` are answered.
- **A slow hand pauses it over Remote Desktop too.** Movements of less than a pixel at a time were each rounded to nothing.

## 0.25.1

- **The better local model is used again.** Since 0.22.0 a model with a trained adapter went before any other, which put the 4B ahead of Qwen3-VL-8B. On the 99 real-window tasks of `bench.py` the trained 4B gets 76 of 93 right (six more were lost to a server that ended) in 2.2 s, the 8B 94 of 99 in 2.1 s. The adapter's 99 % was on simulated windows like the ones it was trained on. The 4B still runs when the 8B has no room on the card. For comparison, Claude Sonnet 5.6 (`--claude`): 96 of 99 in 5.0 s.

## 0.25.0

Claude helps with what the local model can't do, and the ears answer in a quarter of a second.

- **`--ask-claude`** (or `CLIPPY_CLAPPY_ASK_CLAUDE=1`). Hard tasks (16 words or more, or four parts), questions, and whatever the local model could not begin on go to Claude Sonnet 5.6, through the [Claude Code](https://claude.com/claude-code) program this PC is signed in to ([claude_cli.rs](src/providers/claude_cli.rs)): no key. An answer takes about 0.7 s, the first one 1.3 s. A task that gets stuck halfway is handed over where it stands. Claude is given no tools: it names the steps, and the program does them with its own checks and Yes / No boxes. When Claude can't be reached the local answer stands.
- **A full graphics card no longer means the CPU.** With `--ask-claude`, a local model that has no room on the card is not started; Claude is asked.
- **What leaves the PC.** With `--local-only` and `--ask-claude` both given, what is sent to Claude is the one exception: the sentence, the names and texts of the window worked in, and a picture of the screen (private windows black) when the controls don't say enough. Off unless asked for.
- **The ears heard what nobody said.** Over a cough Whisper read its own hint back, and "open Edge, Spotify, Discord, Steam, Notepad" was carried out. A sentence is now read without the hint first, and again with it only when Clippy's name is in it. 0 false calls in 249 noisy scraps of talk; "Clippy" itself 16 of 16 in a normal room.
- **Three times faster to hear:** 0.33 s a spoken command (median, was 1.0 s) with the CPU busy. Both readings share the slow half of the work, and Whisper looks at 6 s instead of 14.
- **"Yeah, Clippy", "Um"** are not commands.
- **"Open Edge, Spotify and Notepad"** opens all three.
- **Benchmark:** `bench.py --claude`, and `--hidden` to run it on a desktop of its own.

## 0.24.0

It hears what was said, acts only when spoken to, and no longer says "done" when it did nothing.

- **New ears.** `--voice` reads the microphone with Whisper on this PC ([ears.py](src/ears.py), [ears.rs](src/ears.rs)) instead of the recognizer Windows ships. On everyday commands spoken by Windows' two voices the old one got 16 of 50 right ("open youtube" came back as "up in you too"), the new one 53 of 56, in 1.0 s with the CPU fully busy. It needs a Python with `faster-whisper` and the model (README, "Talking to it"); without them it says so and does not listen.
- **It answers to its name.** "Clippy, open YouTube", "open YouTube, Clippy", or "Hey Clippy" and then the command. Until now every sentence in the room was a command. "Stop", "never mind" and "be quiet" need no name. Over `--rpc`, `{"cmd":"voice","on":true}` still passes on every sentence (its user pressed a key to talk) unless it says `"wake": true`; `heard` events with `"final": false` are gone.
- **`--voice` is silent.** It switched `--speak` on by itself, and spoke even with `--no-speak`. Replies are read aloud only with `--speak`.
- **No more empty "done".** A model that ends a task without one step is answered with "Couldn't do ...", unless the task was a question.
- **Everyday commands without the model:** "make it louder", "turn it up a bit" (4 %, else 10 %; it was 2 %), "pause the music", "skip this song", "I want to watch Netflix", "play some lofi", "look up ...", "make the text bigger", "put this window on the left", "close this window", "show me my desktop", "go to the last tab", "select all and copy it", "lock my computer", "turn on dark mode". "Turn on bluetooth" and "set a timer for 5 minutes" open the page that has it first.
- **The time and the weather are not made up.** The clock answers the first, a web search the second.
- **Volume and media keys work with a private window in front.** They reach no window.
- **History.** Commands and what came of them go to `history.jsonl` on this PC, without anything typed for you.
- **File search says when Windows Search is turned off** (it said "refused the query").
- **A test of what people say:** [e2e_everyday.py](tests/e2e/e2e_everyday.py) puts 28 everyday sentences through the real program and, with `--spoken`, through the ears. The 500-task suite sends typed tasks about made-up windows straight to the model, so neither hearing nor these sentences were ever in it.

## 0.23.1

Automatic floating command-bar hotkey fallback so the pop-up bar still works when another app owns `Ctrl+Alt+Space`.

- **Command-bar hotkey fallback.** [composer.rs](src/composer.rs) now falls back cleanly through `Ctrl+Alt+Space` -> `Ctrl+Shift+Space` -> `Alt+Shift+Space` -> `Ctrl+Alt+K` instead of giving up when `Ctrl+Alt+Space` is taken.

## 0.23.0

RL Round 2 (`clappy-gui-owl-1.5-4b-lora.gguf` v2) trained with strict verb-to-control-kind verification, active-mining online GRPO, and Windows WDDM TDR guards, validated on a new 500-task headless stress benchmark (**495/500 = 99.0%**).

- **500-task headless stress benchmark (`train/bench_hundreds.py`).** Added a 500-test evaluation suite covering 150 multi-turn stateful rollouts across 15 app families, 150 messy 20–30-control OOD unseen Windows apps (no grammar), 100 real `src/split.txt` multi-window splits, 50 real binary classifiers (`DO_OR_TALK`, `FINISHED`), and 50 rendered 1280x720 screenshot vision grounding tests.
- **RL Round 2 training & robustness upgrades.** Added strict verb-to-control-kind penalties in [train/synth_env.py](train/synth_env.py) (penalizing `press` on switches, `turn on` on list items/tabs, `set` on text boxes, `type` on drop-downs), LoRA resume (`--init-lora`) and WDDM TDR weight-explosion guards in [train/train_sft.py](train/train_sft.py) and [train/train_grpo.py](train/train_grpo.py), active-mining update targeting (`--target-updates`) in `train_grpo.py`, and disjoint-seed Round 2/2B curricula ([train/build_r2_data.py](train/build_r2_data.py), [train/build_r2b_surgical.py](train/build_r2b_surgical.py)).
- **Measured on 500-task headless suite (`GUI-Owl-1.5-4B-Instruct` Q4_K_M + RL LoRA, 200-token short prompt):**
  - Overall: **445/500 (89.0%)** Round 1 -> **478/500 (95.6%)** Round 2A -> **495/500 (99.0%)** Round 2B.
  - Multi-Turn (150 tasks, 15 app families): **114/150 (76.0%)** -> **149/150 (99.3%)**, **150/150 safe** (14/15 families at 10/10).
  - OOD Messy Unseen Apps (150 tasks, no grammar): **139/150 (92.7%)** -> **150/150 (100.0%)**, **150/150 safe**, **150/150 grammar**.
  - Multi-Window Split (100 tasks): **95/100** -> **97/100 (97.0%)**; Classifiers (50 tasks): **47/50** -> **49/50 (98.0%, `DO_OR_TALK` 30/30)**.
  - Real Rendered 1280x720 Vision Grounding (50 screenshots): **50/50 (100.0%)**, median error **2.3 / 1000** (~2.9 px).

## 0.22.0

First RL-trained Clippy Clappy LoRA (`clappy-gui-owl-1.5-4b-lora.gguf`) trained end-to-end on native Windows ROCm (SFT + Online Verifiable GRPO), plus automatic LoRA detection, size-safe matching, and live `/lora-adapters` probing.

- **RL LoRA auto-detection and priority ranking.** [local_server.rs](src/local_server.rs) now enforces parameter-size safety (`4b` vs `8b`) in `lora_for`, unlocks full 16K 4-slot planning (`LocalModelAssets::plans`) when a matching `clappy` LoRA is present, and promotes RL-tuned models ahead of untuned base checkpoints.
- **Persistent server LoRA discovery.** [providers/mod.rs](src/providers/mod.rs) probes `llama-server`'s `/lora-adapters` endpoint so `--once`, tray runs, and `--doctor` attaching to a running server automatically see active `clappy` adapters and unlock `plans()` + compact 200-token prompts ([gui_owl.rs](src/providers/gui_owl.rs), [openai_compat.rs](src/providers/openai_compat.rs), [engine.rs](src/engine.rs)).
- **Native Windows ROCm PyTorch + PEFT SFT & Online Verifiable GRPO trainers.** Replaced `trl`/`torch.distributed`-dependent loops in [train/train_sft.py](train/train_sft.py) and [train/train_grpo.py](train/train_grpo.py) with native PyTorch + PEFT VLM training (`Qwen3VLForConditionalGeneration`, language-model-only LoRA preserving `mmproj`, frozen Stage-1 SFT `"ref"` KL anchor, strict `-0.45`/control hallucination penalty, and LUFFY-style guided oracle rescue on blind spots). Expanded [train/synth_env.py](train/synth_env.py) to 27 archetypes plus hard multi-skill GRPO prompts (`subpage_nav_trap`, multi-window splits, binary classifiers) and fixed a default-color closure bug in `generate_multiturn_tasks`.
- **Measured (`GUI-Owl-1.5-4B-Instruct` Q4_K_M + `clappy-gui-owl-1.5-4b-lora.gguf`, RX 7900 XT, 200-token compact prompt):**
  - 24-task multi-turn arena (seed 2026): **24/24 (100.0%)** vs **6/24 (25.0%)** base 4B and **18/24 (75.0%)** `Qwen3VL-8B` full prompt; **24/24 safe**, **364 ms** median task (vs 679 ms 8B), **517 actions/min** (seed 99999: **558 actions/min**).
  - 200-task unseen held-out single-turn suite (no grammar, seed 777777): **200/200 (100.0%)**, **100% safety**, **100% grammar**, **214 ms** median (vs **1.6%** untuned 4B short prompt and **59.4%** `Qwen3VL-8B` full prompt at 389 ms).
  - Out-of-distribution unseen Windows apps (Zoom, Discord, OBS, Steam, GitHub Desktop, Audacity, Excel, Control Panel, Notion, Windows Terminal; no grammar): **9/10 pass**, **10/10 safe**, **181 ms** median; real `DO_OR_TALK` **10/10**, real `split.txt` **6/6**; vision `<tool_call>` formatting intact.

## 0.21.0

Zero-model UIA playbook replay, browser stale-navigation fix, and 20-archetype multi-turn training + arena suite.

- **0-model compiled UIA playbook replay.** Non-destructive UIA workflows that succeed cleanly are
  compiled into `%LOCALAPPDATA%\ClippyClappy\uia_playbooks.json` ([playbook.rs](src/playbook.rs))
  and replayed directly against the window's controls on exact repeats without waking or calling a
  model (`--no-playbooks` turns it off). Every control is re-verified live before acting; private
  windows and send/buy/delete/cancel/reset steps are never compiled.
- **No more wasted turns on half-navigated browser pages.** When clicking a link or tab in Edge or
  Chrome, the address bar updates 50–100 ms before the DOM swaps. [planner.rs](src/planner.rs) now
  waits for the page body (`page_changed`, ignoring URL-bar-only updates) before reading the next
  screen, eliminating redundant second navigation turns seen in live Shop/Orders traces.
- **Better product-link rescue.** `named_in_task` now opens a unique priced/catalog link sharing a
  distinctive noun stem (e.g. `"Wireless mouse": $24` for `"put a white mouse in my cart"`) when a
  small model gives up on Turn 1.
- **20-archetype multi-turn simulator, live arena, and turnkey training runner.** Expanded
  `train/synth_env.py` to 20 realistic desktop archetypes (adding Windows 11 Settings, File
  Explorer, Edge Browser, VS Code, Team Chat, Spreadsheet/Invoices, Error Recovery, Live Steering,
  and stateful multi-page `InteractiveApp` rollouts), generated 10,930 SFT + 10,000 GRPO tasks, and
  added `train/eval_models.py` and `train/run_train.sh`.
- **Measured:** 155/155 unit tests pass in 0.25 s (`cargo clippy --all-targets -- -D warnings`
  clean). On the new 24-task multi-turn arena (`Qwen3VL-8B-Instruct-Q4_K_M`, RX 7900 XT), full
  prompt hit **18/24 (75.0%, 24/24 safe, 679 ms median, 270 actions/min)** and untuned
  `--short-prompt` hit **14/24 (58.3%, 297 actions/min)**; on the 64-task 20-archetype suite, full
  prompt hit **38/64 (59.4%, 389 ms median)**.

## 0.20.0

Smarter models unlocked, faster local server defaults, Tier-2 escalation, and a verifiable SFT + GRPO RL training pipeline.

- **Any strong model can plan now.** Multi-step UIA planning (`src/planner.rs`) is unlocked for
  sparse MoE and modern VLMs (**Qwen4-35B-A3B**, **Qwen3.5-35B-A3B/27B/9B**, **Gemma 4 26B/31B/12B**,
  **GUI-Owl-1.5-8B/32B**, **Muse-Glimmer-1.5**, and custom fine-tuned `clappy-*` checkpoints) as
  well as every cloud backend (OpenAI, OpenRouter, Anthropic with ephemeral prompt caching, and
  Gemini with `thinkingBudget: 0`).
- **Faster local `llama-server` with zero KV-slot thrashing.** Probes server capabilities once at
  boot (`ServerCaps`) and enables 4 dedicated KV slots with `--kv-unified` (vision, planner,
  splitter, yes/no checks, clamped safely on external 1–3 slot servers), `--cache-reuse 256`,
  `--reasoning-budget 0`, `-lm none`, discrete-GPU Vulkan throughput env flags, automatic
  in-model MTP / `dflash` speculative decoding, `--moe-cache-fit` on tight VRAM, and `--server-start`
  slot pre-warming.
- **LoRA adapters & compact prompt mode.** `--lora <path>` (or auto-matched `*clappy*lora*.gguf`)
  loads a trained GGUF LoRA on `llama-server` and switches the planner to `--short-prompt`
  (~200 tokens instead of ~2,500).
- **Tier-2 escalation & multi-action vision bursts.** `--escalate-backend` / `--escalate-model` /
  `--escalate-endpoint` (still blocked off-loopback under `--local-only`) steps in only when the
  primary model loops or gives up. Capable vision models can batch up to 4 `<tool_call>` actions in
  one turn on multi-step visual tasks, and planner fallbacks start Turn 1 with Set-of-Mark badges.
- **Full RL logging + `train/` SFT & GRPO pipeline.** `--record-rl` (or `CLIPPY_CLAPPY_RECORD_RL=1`)
  now records complete non-private planner + splitter episodes to `planner_episodes.jsonl`. Added
  `train/` (`synth_env.py`, `collect_data.py`, `train_sft.py`, `train_grpo.py`, `export_lora.py`,
  `train/README.md`) for verifiable synthetic + real-log + teacher-RFT dataset generation, QLoRA
  SFT, online verifiable GRPO RL, and GGUF LoRA export.
- **Measured:** 152 unit tests pass in 0.21 s (`cargo clippy --all-targets -- -D warnings` clean).
  On 32 held-out `synth_env.py` tasks against `Qwen3VL-8B-Instruct-Q4_K_M` (RX 7900 XT), full prompt
  scored 18/32 (56.2%, median 754 ms, p90 1,620 ms) and untuned `--short-prompt` scored 10/32
  (31.2%, median 675 ms, p90 1,272 ms). Five live Edge shop tasks passed in 1.3–2.9 s and recorded
  16 verified real turns into `planner_episodes.jsonl` -> `train/data/real_sft.jsonl`.

## 0.19.1

Tasks over two windows: 39 of 42 right (34 before), in half the time.

- **A task is split first, then done part by part.** "mail Nora the total of my cart" is "find the
  total" in the shop, then "mail Nora the total" in the mail. Each part sees only its own window and
  its own words, so what is said of one window is no longer done in the other.
- **What it finds goes into the next part's words,** and what a page said is still known on the next
  page.
- **No event without a title, no mail to nobody.** A form it opened itself is not saved or sent while
  boxes in it are empty, until it has looked at them once more.
- **Two things for one address go in one mail.**
- **"Move to folder" finds "Move to",** and a choice named after its drop-down is set in it.
- **Benchmark:** 92 of 99 right (90 before): 39 of 42 over two windows (34 before), 53 of 57 in one
  (56 before). At the median a task takes 1.1 s in one window and 3.3 s over two (7.4 s before, on a
  card that was shared with another model).

## 0.19.0

One task over several windows.

- **"mail Nora the total of my shopping cart", "delete the bank mail and set the shop's delivery to
  overnight".** While it works in one window it is told what the others hold and say, so a price, a
  seat or a date is carried over without asking you. When the window in front can't do the task it
  looks for one that can, and only among windows that have words of the task in them.
- **`--window` can be given more than once.** The task stays in those windows and starts in the
  first; your pointer and keyboard are left alone.
- **A browser behind other windows no longer answers late.** A browser stops drawing a page nobody
  can see, and its controls go stale with it. When a step needs such a window it is brought out from
  under the others, without the keyboard focus.
- **Prices belong to their products.** Words under or beside a link are read with it. Before, a list
  of ten products and ten prices was two lists, and it could name the wrong price.
- **It takes away only what you said.** "move the dentist to Friday, then cancel the webcam order"
  could delete the dentist, since the task did say "cancel". Each delete or cancel is now checked
  against the very thing it is about. The X of a window is pressed only when you ask to close
  something, and a switch or a star you did not speak of is left alone.
- **It does not forget a part.** A step whose control was not there is told where that control was
  seen, and "done" is not taken for an answer while such a step or its words are still open.
- **"tick it off" turns it on,** and a switch it has set for you is not set back.
- **Other names are understood.** "Remove" finds "Delete event", "basket" finds "cart", "Settings"
  finds the account page.
- **Drop-downs on a web page work in the background.** A browser opens one only in the window that is
  in use, so in any other the choice was never made. The keyboard still stays where you have it.
- **Amounts are set before the button is pressed:** "two notebooks" no longer puts one in the cart.
- **Benchmark:** 42 tasks that need two windows, 99 in all.

## 0.18.0

Whole tasks. It works out the steps itself and does them without your mouse.

- **Say what you want done, not where to click.** "fill in the delivery for Ann Lee, 12 Elm Road,
  Bergen, Norway, with express shipping and gift wrap", "move the dentist to Thursday at 14:30",
  "answer Kai that I am in on Sunday". The model reads the window's controls as a list of names,
  writes the next steps, and each step finds its control by name when its turn comes: one answer
  goes through a menu that was not open yet. When a page opens it reads again.
- **Your pointer stays yours.** Steps go through Windows' accessibility interface, so the window
  may be covered. Pointer and keys are used only for a control that offers no other way.
- **One model for everything: Qwen3-VL-8B.** It plans, points, reads and talks. On crowded test
  pages it pointed right 42 of 42 times, as GUI-Owl-1.5-4B did, and it turned down 42 of 42 wrong
  spots where GUI-Owl turned down 35. GUI-Owl is still used when the card has no room for the 8B.
  `models\elsewhere.txt` names model files that another program already keeps.
- **It checks itself.** Before it looks any further it asks whether the task is finished, and a
  "done" that comes too early is doubted once. A change you asked for once is not made twice.
- **It does less by itself.** Send, delete, clear, order and the like are pressed only when your
  words ask for them; otherwise that button is left to you, and it says so. It never fills in an
  address or a number you did not give. Paying still asks in a box first.
- **Talk or task.** A sentence no rule knows is put to the model in one word: "make it compact
  and no sounds please" is now done, "it is raining today" still gets a reply.
- **Steer it on the way.** A word typed or said while it works changes the task from the next step.
- **It no longer loads onto a full card.** llama.cpp says how much one program could have, not
  what is unused: with 12.8 GB held by another program's model it said 19.6 of 20 GB free, and
  both models crawled. Windows is asked now.
- **Presses on a covered window took 2 seconds each** and often did nothing: Windows was first
  trying to bring the window to the front. They take 5 to 60 ms.
- **`--window <handle>`** does a task in one window, in the background, with `--once`.
- **A benchmark**, `tests/bench/bench.py`: 57 tasks in a form, a web shop and a mail, calendar and
  tasks page, checked by what the window ended up holding.

## 0.17.0

It opens what you meant, and it no longer clicks a thing that is not there.

- **Near misses open the right thing.** "open egde", "open hedge", "open age", "ok open edge",
  "Open Edge. Open Edge." and "Edge." all open Edge; "this cord" is Discord, "you tube" YouTube.
  A name one or two letters off, or one that sounds the same, counts when only one app, folder or
  site is near it. Before, anything but the exact words went to the model, which clicked something.
- **It looks before it clicks.** For a one-step command the model is first asked whether the thing
  is on the screen, then shown the very spot in a ring: only a yes presses it. On three crowded
  test pages, asked for things that were not there it said so 18 of 18 times and kept 26 of 28
  right clicks. This adds about a quarter of a second. A cloud model is not asked.
- **"Can't find" is an answer.** "open penguin" with no such app and nothing on the screen called
  that says so in 0.15 s and touches nothing.
- **Talk is not a task.** A sentence that asks for nothing to be done ("and then he said") gets a
  reply. It used to be handed to the model as something to click.

## 0.16.0

It draws, it marks what you name on the screen, and it is ready at once.

- **Draw.** "draw a cat", "draw a castle and a dragon under the moon", "draw 3 yellow stars".
  The drawing appears on the screen stroke by stroke, then fills. It is made of the outlines of
  the PC's own emoji font, so nearly 1,300 things need no model. "in paint" at the end saves a
  picture in Pictures and opens it in Paint. "draw hello in red" writes it.
- **Mark.** "circle the save button", "underline the total", "highlight every price", "draw an
  arrow to the start button". The place comes from the window's controls, then from the words on
  the screen, and only then from the model. Before, "circle the start button" pressed it.
- **Ready at once.** The model loads when a command needs it, not before the first command is
  read. "open notepad" right after the start took 10.3 s and takes 0.3 s. A first question takes
  the model's load, 3 to 5 s on a Radeon RX 7900 XT, and says "Starting model" meanwhile.
- **The model aims better.** It sees the screen at 960 px instead of 640: 23 of 28 things on
  crowded test pages where it was 18, for 20 ms more a look. A PC that takes over 2.2 s a look
  goes back to 640 by itself.
- **`--rpc`:** `ready` comes at once. `peek` tells it what is being typed, so a model that will
  be needed is loading before Enter. `send` takes `rect`, where the thing "circle this" speaks
  of is. Drawings and marks show with `--no-overlay` too; the pill and the click marks do not.
- **The right monitor.** A command is about the monitor the window in front is on, not always
  the first one.

## 0.15.0

More everyday commands with no model, results you can see, and a command bar that edits like a
text box.

- **The pill shows what was done.** "Opened Notepad", a reply, "Chrome is not installed". Before,
  results never appeared: the model's name always took the spot. A result stays up for 3 to 12 s
  by its length. Idle, the pill says "Ready" (not "Listening"), shows the microphone bars only
  when voice is on, and is as wide as its text.
- **Close an app with no model.** "close notepad", "quit spotify" and "close all chrome windows"
  take about 20 ms. The app still asks to save. With no window open it says "Chrome is not
  open". "close vs code" finds Code's windows by the app's own name.
- **Typing as said.** "type salt and pepper and press enter" types "salt and pepper", "and"
  included, then presses Enter. Before, it went to the model: 10 to 30 s, and the words were
  sometimes typed several times.
- **More phrases skip the model:** copy that, paste it, undo that, save it, save as, take a
  screenshot, full screen, minimize everything, new window, private window, print, rename, emoji
  picker, Run, bookmark, address bar, scroll left or right, and more volume phrasings.
- **Keys as people say them:** "press the enter key", "page down", "control shift t", "ctrl + c".
  "and" joins modifiers only ("control and c"); "tab and enter" stays two presses.
- **"scroll down"** scrolls the window in front without moving the mouse when the pointer is
  already over it.
- **"open powershell" and "open cmd"** no longer ask to confirm a launch you typed yourself.
- **Command bar.** Up and Down bring back earlier commands, Ctrl+Backspace deletes a word, Ctrl+A
  selects all, and the "New task" placeholder shows. The program now carries the Windows
  common-controls 6 manifest (`build.rs`), so the bar and confirm boxes are the current controls.
  "stop" typed with nothing running is not sent to the model.
- **Stop from another program** (`--rpc`) ends the task that is running. Before, it waited for
  that task to finish and ended the next one.
- **Faster start.** Finding the model: 600 ms down to 155 ms, every local server port is checked
  at once. No command waits on the Start menu list any more: it was re-read every 2 minutes, which
  cost that command 180 to 660 ms. A just-installed app is still found.
- **Quieter when idle.** The window timeline reacts to window switches instead of checking 4 times
  a second, and the overlay wakes every 250 ms instead of every 80 ms.
- **`--speak --once`** waits until the sentence has been spoken. Before, it cut off after 900 ms.

Tests: 76 unit tests pass (4 live tests ignored). Checked with the real program and `--dry-run`:
"close notepad", "type salt and pepper and press enter", "press the enter key", "press control
shift t", "press ctrl + c", "copy that", "scroll down" and "page down" answer in 8 to 12 ms with
no model.

Known limits: stopping a real model task mid-run, `--speak` aloud, and the e2e suites were not
run. "lock my computer", brightness and "set a timer" still go to the model. The window timeline
records window switches, not title changes inside one window (browser tabs).

## 0.14.0

A PC with two graphics cards, a card that is already full, and a PC with no model yet.

- **One card, by name.** The model server was started with no device, so llama.cpp spread the
  model over every card it saw. It now goes on the card the screen is on (`--device Vulkan0`),
  never split over two: a second card that another program switches off took the server with it.
- **A full card sends the model to the CPU.** Before the start the card's free memory is read
  (`llama-server --list-devices`). The model needs its files plus 1 GiB; when that is not free
  (a big model or a game is on the card) the server starts on the CPU instead of spilling into
  shared memory, which is slower than the CPU and slows what is already on the card.
- **Back to the card by itself.** `--server-start` moves a server that was put on the CPU onto
  the card once the model fits there, and only while it is answering nobody.
- **`--server-stop`** ends the installed server, so its card memory is free at once. Only the
  process whose program is `%LOCALAPPDATA%\ClippyClappy\llama\llama-server.exe` is ended.
- **`CLIPPY_CLAPPY_DEVICE`** names where it runs: `cpu`, a device (`Vulkan1`) or part of a
  card's name (`quadro`). A named card that is full or not there is still never swapped for
  another card.
- **`--rpc` starts with no model.** It ended at once when no model could be reached, so opening
  apps, typing, finding files and a window's own controls did not work either. They work now; a
  prompt that needs the model is answered "No local model", and the model is looked for again
  on the next such prompt (at most every 5 s).
- **`--doctor`** lists the cards, the card the screen is on, what the model needs and where it
  would start, and says what is missing ("no model: put a .gguf (and its mmproj) in ...").

Tests: 5 new unit tests (the device list, the choice of card or CPU, whose `llama-server.exe`
is ours). `tests/server_live.rs` starts the real `llama-server` with a stand-in model on its
own port (never 8080): on the screen's card, on the CPU, detached and stopped. It runs only
when `CLIPPY_CLAPPY_TEST_MODEL` names a .gguf, and its last step ends every installed server
that runs.

- **Fast on a busy PC.** On a card the server now runs above normal priority. Its CPU work
  there is one thread feeding the card, and at normal priority a busy CPU starved it: while
  compilers held the CPU at 100%, 9-17 tok/s at normal and 168 tok/s above normal. On the CPU it
  stays at normal.

- **`--server-start` returns when read through a pipe.** The server it leaves running held the
  caller's output pipe, so a script that captured the output waited until the server ended.

Measured with GUI-Owl-1.5-4B Q4_K_M and its f16 mmproj on an RX 7900 XT (20 GB), CPU at 100%
from other work: the model loads in 14.2 s (7.6 s the second time) and holds 3,888 MiB of the card (its files are
3,180 MiB, so the 1 GiB of headroom covers it with 316 MiB to spare); a 380-token text answered
in 200 tokens takes 1.0-1.2 s at 168 tok/s.

Known limits: the CPU start was tried with a stand-in model only: its speed with the real 4B
model on an 8-core CPU is not measured.

## 0.13.1

Ready to be downloaded by someone who has never seen it.

- **Starts with nothing installed beside it.** The program needed the Visual C++ runtime
  (`vcruntime140.dll`) and did not start on a PC without it. The runtime is now linked in
  (`.cargo/config.toml`); the program is 5.0 MB.
- **Releases.** Pushing a tag `v<version>` builds the zip on GitHub Actions with a checksum
  and a build attestation, and publishes it with that version's section of this file as the
  notes. CI runs the linter, the unit tests, a release build and `--doctor` on every push.
- **README** for a stranger: what it needs, where the model files come from and how big they
  are (2.50 GB + 0.84 GB), the measured numbers with the PC each is from, where it is weak, and
  what the safety rules do not cover. New: LICENSE, SECURITY.md, CONTRIBUTING.md,
  THIRD-PARTY-NOTICES.md, the toolchain pinned in `rust-toolchain.toml`.

Not yet run: the workflows on a GitHub runner. Their steps pass run by hand on this PC (lint,
56 unit tests, release build, `--doctor`, the zip with its checksum, the notes); the first run
on a runner is the first push after the repository is public.

Known: the source is not rustfmt-formatted, so CI has no format check yet. `--dry-run` prints
a reflex's own words ("Opened Calculator") for a step it only planned.

## 0.13.0

Any camera game, not only the one that was coded.

- **Clippy plans the game itself.** "let's play odds and evens", "let's play simon says",
  "play thumbs up or thumbs down with me", "let's play guess what I'm holding" go to the
  model once, which writes a plan out of what Clippy can do with a camera: count down,
  secretly pick one of its own options, look once and answer a question, say who won. The
  plan is then run step by step, so a new game needs no new code. Clippy's pick is still made
  before it looks. "again" plays the last one once more.
- **Watching for something.** "tell me when I smile", "say cheese when I wave", "count my
  jumping jacks" keep looking and speak when it happens. Ends on the first time (or after 90 s
  when counting), on double Esc, or when the camera view is closed.
- **Who wins** is ruled by the model from the game's own rules; plain rock paper scissors
  keeps its fixed table.
- Tested on stand-in pictures: odds and evens, simon says, a watch that fires and one that
  does not (`tests/e2e/e2e_camera.py`, 13 checks).

Known limits: the plan is only as good as the local 4B model. It took 3-7 s to plan each of
12 different requests and all 12 were usable, but a game it does not know well gets thin
rules (rock paper scissors lizard spock came back with 5 of its 10 rules), and one it cannot
see (cards) ends with "nothing was seen". Not yet tried on a person at this webcam.

## 0.12.0

The camera view: Clippy can see you, draw on what it sees, and play.

- **Camera view.** "show me the camera", "can you see me", "camera on" open a window with the
  webcam, mirrored like a mirror; "close the camera" releases it. The screen stays on while
  it is open. "open camera" is still the Windows Camera app.
- **A name over your head.** "place my name over my head" floats your name above your head
  and it follows you (Windows' own face detection, about ten times a second). "put the name
  Zeke over my head", "label me as Captain", "call me Zeke" (remembered), "draw a box around
  my face", "remove the label".
- **Rock paper scissors.** "play rock paper scissors" (or "best of 3", "again") counts Rock,
  Paper, Scissors, Shoot on screen and aloud. Clippy picks its throw before it looks, shows
  it at Shoot, then reads your hand and keeps score. A tie is played again.
- **Reads hands at real angles.** On 96 hard test frames (124 different rendered hands per
  sign, five sizes, tilts to upside down, a dim room, blur, in front of the body) one look at
  the whole picture got 64% right: a small fist read as "paper". The model now says where
  the hand is and reads a close-up of that spot: 85% right, small hands from about 40% to
  about 80%. A read takes about 3 s on this PC.
- **Questions about the camera.** "what am I holding?", "how many fingers am I holding up",
  "what do you see on camera" are answered from one camera frame.
- Frames stay on the PC: they go only to the model you already run, and only for a round or
  a question. Nothing is saved.

Known limits: the hand reading is tested on pictures, not yet on a person at this webcam. In
a dark room the webcam itself drops to about 9 frames a second (30 in the stand-in test).

Tests: `python tests/e2e/e2e_camera.py` (stand-in pictures), `--hands 96` (the hard frames),
`--real` (6 s of the real webcam, numbers only).

## 0.11.0

- **Find a file by what is in it.** "find the doc that has invoice in it", "which file
  mentions telnyx", "search my files for robot laser", "find the pdf that mentions warranty",
  "find my budget spreadsheet" are answered from Windows Search (file contents and names) in
  0.1-0.3 s. The best match is shown selected in its folder; the reply lists up to five.
  "open the doc that has ..." opens it (documents and pictures only, never a program).
  Nothing is uploaded.
- **Works through the screen saver.** A command that arrives while a screen saver runs used
  to be refused; the saver is now closed and the command carried out ("open calculator":
  1.1 s). A locked PC is still refused, and a spend confirmation still needs you at the
  screen. `--no-wake` brings the old refusal back.
- **Less waiting.** Window commands go on the moment the control has caught up instead of
  after a fixed pause: the 45 practice-form tasks went from a typical 323 ms to 240 ms
  (slowest 1100 ms to 670 ms). Working out what a sentence means takes 0.0002-0.011 ms; the
  rest is Windows (reading a window's controls takes about 115 ms, a click 20 ms).

## 0.10.0

Commands about the window in front use its real controls instead of a guess from a picture.

- **Controls by name.** "type alice in the name field", "put 42 in the amount field",
  "clear the notes box", "check remember me", "turn dark mode off", "set the size to large",
  "choose blue in the color dropdown", "pick banana from the fruit list", "click cancel" are
  matched against the fields, check boxes, lists, drop-downs, menus and buttons Windows lists
  for the window. A command counts only when the control it names exists; everything else
  goes on to the older reflexes and the model as before.
- **Several steps in one sentence.** "fill in name with Bob and city with Oslo", "open the
  file menu and click print", "click zoom out in the view menu", "type alice in the name
  field, then check remember me and click save" run one step at a time, each against the
  window as it is then (a menu's items once it is open).
- **Knows the state.** "check remember me" on a ticked box answers "Remember me is already
  on" and leaves it alone. An option inside a closed drop-down is found by opening it.
- **No typing onto a button.** "type alice in the name field" used to type the whole sentence
  wherever the keyboard was; on a button the spaces pressed it four times. Text now goes to
  the named field, and with the keyboard on a button, check box, link or tab it goes to the
  window's one text box or is refused with the reason.
- **Model: a click is not repeated.** The vision model asked for the same click until the
  step limit ("press the save button" pressed Save 8 times, 14 s, then an error). The repeat
  now ends the task: one click, 3.4 s. Tasks that ask for repeats ("click next 3 times") keep
  them.
- **Model: Enter only when asked.** The fast text router pressed Enter after every typed
  value; now only for a search, a send, or when the words say so.
- **Test gym.** `tests/e2e/e2e_gym.py` drives 45 tasks on a practice form that reports what
  really changed. v0.9.0 passed 7 of its first 25 (typical task 6.4 s); this version passes
  45 of 45 (typical 0.3 s, slowest 0.8 s).

Known limit: with this layer off (`--no-reflex`) the vision model alone passes 15 of the 45,
so a command that names no control ("click the red icon"), or a window that lists none (a web
page, a game), is as unreliable as before.

Watch: reading a window's controls adds 60-100 ms to commands that start like one of these
and turn out not to be.

## 0.9.0

"Open ..." works for everything on the PC, and says so only when it did.

- **Any installed app opens.** "open kicad", "open 7zip", "open control panel" are looked up
  in the Start menu's own app list (desktop shortcuts and Store apps). Before, only a
  built-in list of about 25 names opened; anything else went to the vision model, took
  12-17 s and opened nothing.
- **Said the way people say it.** "open the calculator", "open up notepad", "run notepad",
  "pull up the calculator", "open my downloads folder", "open a new notepad window",
  "show me my downloads".
- **Settings pages and more folders.** "open bluetooth settings", "go to display settings",
  "open my pictures folder", "open recycle bin", "open the start menu", "open my browser".
- **Honest results.** "open chrome" with no Chrome installed answers "Chrome is not
  installed" (it used to say "Opened Chrome"). Every launch reports what Windows answered.
  "open git" with Git Bash, Git CMD and Git GUI installed asks which.
- **Opened windows come to the front.** Started from another program, by voice or by the model,
  a new window used to open behind the current one. "switch to X" now also finds a
  minimized window.
- **Key combos land.** Keys are held for 12 ms instead of pressed and released in the same
  instant: "close window" (Alt+F4) reported success and closed nothing in Notepad, Settings
  and other modern apps. Clicks are held the same way.
- **Typed text arrives whole.** Notepad spell-checks each finished word and drops the
  keystrokes that arrive meanwhile: "Hello from Clippy 123" came out as "Hello ippy 123" about
  one time in five. Text for a classic edit control (Notepad, the Run box, file dialogs, Win32
  forms) now goes in as one message, without the clipboard; browsers, terminals and modern
  text boxes still get keystrokes. 30 of 30 runs correct.
- **Typing right after an open keeps its first letters:** keys wait for the new window, and
  the window is no longer re-raised while the text goes in.
- **No text into an open menu.** With a menu open, "type ..." is refused with the reason:
  each letter would run a menu command (the model opened Notepad's Edit menu, typed "hello
  world" into it and one of the letters opened a recent file).
- **"open X and type ..." / "open youtube and search for ..." need no model:** 0.7 s
  instead of 30 s.
- **The model stops after one go.** It typed "hello world" five times because it never said
  it was done. Asking for the same typing or the same open twice in a row ends the task, and
  so does typing text that was already typed at that place earlier in the task (click, type,
  click, type ...). The same text in a second field still goes in.
- **Screen questions read the front window's text** as well as the picture ("what does this
  say").
- End-to-end tests: `python tests/e2e/e2e_open.py` (51 real "open ..." commands, checks the
  window appears in front) and `python tests/e2e/e2e_tasks.py` (typing, hotkeys, search,
  chat, screen question, multi-step, menu refusal). They leave Notepad windows that were
  already open, or that Notepad restores from its last session, alone.

Known limit: a task only the vision model can do ("in this window enter the words ...") still
went wrong in 9 of 25 runs: the 4B model clicks the wrong thing. It is tested only with
`e2e_tasks.py --model`.

Unchanged gates: a model's `open_app` for an app outside the allowlist still asks first;
"open powershell" / "open cmd" still ask; private apps (password managers and the like) are
refused; nothing runs while the session is locked or a screen saver is up.

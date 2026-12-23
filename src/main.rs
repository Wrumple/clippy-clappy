//! CLI entrypoint for Clippy Clappy.

use clippy_clappy::capture;
use clippy_clappy::config::{BackendKind, RunConfig, Speed};
use clippy_clappy::{engine, overlay, rpc};
use std::path::PathBuf;
use std::process::ExitCode;

fn print_help() {
    println!(
        "\
Clippy Clappy v{} — Fast, model-agnostic, local-first desktop copilot

USAGE:
  clippy-clappy [OPTIONS] [PROMPT...]

MODEL & NETWORK OPTIONS:
  --backend <kind>     auto | local | openai | openrouter | anthropic | gemini | custom
  --model <name>       Model ID (e.g. Qwen4-35B-A3B, Qwen3.5-35B-A3B, GUI-Owl-1.5-8B, Gemma-4-26B, Qwen3VL-8B-Instruct, claude-sonnet-4-6)
  --endpoint <url>     Custom OpenAI-compatible URL (e.g. http://127.0.0.1:8080)
  --api-key <key>      Override API key (prefer env vars: OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY)
  --lora <path>        GGUF LoRA adapter to load on the local llama-server (auto-detected if named *clappy*lora*.gguf)
  --short-prompt       Use compact planner prompt (auto-on for trained clappy LoRA/models)
  --escalate-backend <kind>  Tier-2 backend for stuck/hard turns (local | openai | openrouter | anthropic | gemini | custom)
  --escalate-model <name>    Model ID for Tier-2 escalation
  --escalate-endpoint <url>  Endpoint URL for Tier-2 escalation (loopback-only when --local-only is set)
  --ask-claude         Hard tasks, questions and what the local model can't do go to Claude, through the
                       Claude Code program you are signed in to (also CLIPPY_CLAPPY_ASK_CLAUDE=1)
  --local-only         Hard firewall: refuse ALL non-loopback network traffic at the socket layer
                       (what --ask-claude sends is the one exception, when you give both)

SPEED & VISION OPTIONS:
  --speed <tier>       fastest (default) | default | deliberate
  --max-edge <px>      Max frame edge sent to model (default: 960)
  --jpeg-quality <q>   JPEG quality 30..95 (default: 76)
  --monitor <idx>      Monitor index (default: 0)
  --no-ground          Disable automatic UIA/OCR clickable map alongside frames
  --no-reflex          Disable 0-ms local reflexes (send every command to the model)
  --no-snap            Disable Magnetic UIA Snap (~2 ms exact control centering)
  --no-wake            Refuse tasks while a screen saver runs (default: close it and carry on)
  --zoom-refine        Always run 2x native-res Zoom-In Crop on non-UIA clicks (auto on retries)
  --no-zoom-refine     Disable 2x native-res Zoom-In Crop refinement
  --no-auto-server     Do not auto-launch local Vulkan llama-server
  --no-composer        Disable Ctrl+Alt+Space floating command bar
  --no-playbooks       Disable local task playbook memory
  --no-overlay         Disable click-through DPI-aware status pill & annotations

VOICE & CONVERSATION:
  --voice              Listen through the microphone: 'Clippy, open YouTube' (offline Whisper, see the README)
  --speak              Read conversational replies and short action confirmations aloud
  --record-rl          Record non-private trajectories for offline RL under %LOCALAPPDATA%\\ClippyClappy\\rl-trajectories
  --rpc                JSON-lines stdin/stdout IPC mode (for Siege Vault and external UIs)
  --window <n>         Do the task in this window (HWND), covered or not, without the pointer; with --once. Again for each more
  --inspect-hwnd <n>   Inspect a specific window HWND (agent/terminal TLDR) and exit with --once

LOCAL SERVER:
  --server-start       Start the local llama-server in the background and exit: on the screen's card
                       when the model fits in its free memory, else on the CPU (CLIPPY_CLAPPY_DEVICE
                       names a card or cpu)
  --server-stop        End that server: its card memory is free at once

TEST A PROGRAM:
  --hunt <what>        Use a program until something breaks, on a hidden desktop: a spec file (see
                       docs/HUNT.md) or the path of an .exe. With a repo in the spec, Claude Code fixes
                       each bug on a branch and the steps are done again on the new build
  --minutes <n>        How long (default: 30)
  --passes <n>         Times everything is tried, once per new build (default: 4)
  --prompts <n>        Bugs sent to an agent at most (default: 12)
  --no-fix             Find and prove bugs, send no prompts
  --no-judge           Ask Claude nothing: rules and known words only
  --pause-while <file> Do nothing while this file exists
  --yield-after <s>    On a shared PC: end when that file has been there this long, and leave an
                       agent's answer to the next hunt, which goes on from there
  --hunt-dir <folder>  Where its reports go (default: %LOCALAPPDATA%\\ClippyClappy\\hunts)
  --fresh              Forget what earlier hunts of it found
  --agent <model>      The model that fixes (default: the one --ask-claude uses)
  --hunt-stop <what>   End a running hunt; the next one goes on from there

SAFETY & CONTROL:
  --private <proc>     Extra process name to black out & block input on (repeatable)
  --dry-run            Plan and show ripples without sending real clicks/keys
  --once               Run the initial prompt once and exit
  --max-steps <n>      Max turns per task in fast-loop mode (default: 24)

DIAGNOSTICS:
  --doctor             Check monitors, local model servers, and API keys
  --smoke-test         Verify live WGC capture, overlay OS window, grounding, and model reply
  --benchmark          Measure local WGC + privacy + downscale + JPEG + grounding latency
  --read-hands <dir>   Read the rock/paper/scissors hand in every picture of a folder
  --render-overlay <p> Render a static preview PNG of the overlay pill and annotations
  -h, --help           Show this help
",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() -> ExitCode {
    capture::process_setup();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cfg = RunConfig::default();
    let mut doctor = false;
    let mut smoke = false;
    let mut benchmark = false;
    let mut server_start = false;
    let mut server_stop = false;
    let mut rpc_mode = false;
    let mut render_overlay: Option<PathBuf> = None;
    let mut read_hands: Option<PathBuf> = None;
    let mut hunt: Option<String> = None;
    let mut hunt_stop: Option<String> = None;
    let mut hunting = clippy_clappy::hunt::Options::default();
    let mut prompt_parts: Vec<String> = Vec::new();

    let mut i = 0usize;
    let mut after_double_dash = false;
    while i < args.len() {
        let a = args[i].as_str();
        if after_double_dash {
            prompt_parts.push(a.to_string());
            i += 1;
            continue;
        }
        if a == "--" {
            after_double_dash = true;
            i += 1;
            continue;
        }
        let next = |i: &mut usize, flag: &str| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("{flag} requires a value"))
        };
        let parsed: Result<(), String> = match a {
            "-h" | "--help" => {
                print_help();
                return ExitCode::SUCCESS;
            }
            "-V" | "--version" => {
                println!("clippy-clappy {}", env!("CARGO_PKG_VERSION"));
                return ExitCode::SUCCESS;
            }
            "--backend" | "-b" => next(&mut i, a).and_then(|v| {
                cfg.backend = BackendKind::parse(&v)
                    .ok_or_else(|| format!("unknown --backend {v:?}"))?;
                Ok(())
            }),
            "--model" | "-m" => next(&mut i, a).map(|v| cfg.model = Some(v)),
            "--endpoint" | "-e" => next(&mut i, a).map(|v| cfg.endpoint = Some(v)),
            "--api-key" => next(&mut i, a).map(|v| cfg.api_key = Some(v)),
            "--lora" => next(&mut i, a).map(|v| cfg.lora = Some(PathBuf::from(v))),
            "--short-prompt" => {
                cfg.short_prompt = true;
                Ok(())
            }
            "--escalate-backend" => next(&mut i, a).and_then(|v| {
                cfg.escalate_backend = Some(
                    BackendKind::parse(&v)
                        .ok_or_else(|| format!("unknown --escalate-backend {v:?}"))?,
                );
                Ok(())
            }),
            "--ask-claude" => {
                cfg.ask_claude = true;
                Ok(())
            }
            "--no-ask-claude" => {
                cfg.ask_claude = false;
                Ok(())
            }
            "--escalate-model" => next(&mut i, a).map(|v| cfg.escalate_model = Some(v)),
            "--escalate-endpoint" => next(&mut i, a).map(|v| cfg.escalate_endpoint = Some(v)),
            "--escalate-api-key" => next(&mut i, a).map(|v| cfg.escalate_api_key = Some(v)),
            "--local-only" => {
                cfg.local_only = true;
                Ok(())
            }
            "--speed" => next(&mut i, a).and_then(|v| {
                cfg.speed =
                    Speed::parse(&v).ok_or_else(|| format!("unknown --speed {v:?}"))?;
                Ok(())
            }),
            "--max-edge" => next(&mut i, a).and_then(|v| {
                cfg.max_edge = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --max-edge {v:?}"))?
                    .clamp(320, 2048);
                Ok(())
            }),
            "--jpeg-quality" => next(&mut i, a).and_then(|v| {
                cfg.jpeg_quality = v
                    .parse::<u8>()
                    .map_err(|_| format!("invalid --jpeg-quality {v:?}"))?
                    .clamp(30, 95);
                Ok(())
            }),
            "--monitor" => next(&mut i, a).and_then(|v| {
                cfg.monitor_index = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --monitor {v:?}"))?;
                Ok(())
            }),
            "--max-steps" => next(&mut i, a).and_then(|v| {
                cfg.max_steps = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-steps {v:?}"))?
                    .clamp(1, 100);
                Ok(())
            }),
            "--private" => next(&mut i, a).map(|v| cfg.extra_private.push(v)),
            "--no-ground" => {
                cfg.hybrid_grounding = false;
                Ok(())
            }
            "--no-reflex" => {
                cfg.use_reflexes = false;
                Ok(())
            }
            "--no-snap" => {
                cfg.magnetic_snap = false;
                Ok(())
            }
            "--no-wake" => {
                clippy_clappy::capture::WAKE_SCREEN_SAVER
                    .store(false, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "--zoom-refine" => {
                cfg.zoom_refine = true;
                Ok(())
            }
            "--no-zoom-refine" => {
                cfg.zoom_refine = false;
                Ok(())
            }
            "--no-auto-server" => {
                cfg.auto_server = false;
                Ok(())
            }
            "--no-composer" => {
                cfg.use_composer = false;
                Ok(())
            }
            "--no-playbooks" => {
                cfg.use_playbooks = false;
                Ok(())
            }
            "--voice" => {
                cfg.use_voice = true;
                Ok(())
            }
            "--speak" => {
                cfg.speak_replies = true;
                Ok(())
            }
            "--no-speak" => {
                cfg.speak_replies = false;
                Ok(())
            }
            "--record-rl" => {
                cfg.record_rl = true;
                Ok(())
            }
            "--rpc" => {
                rpc_mode = true;
                Ok(())
            }
            "--window" => next(&mut i, a).and_then(|v| {
                let n = v.trim().trim_start_matches("0x");
                let hex = n.len() != v.trim().len();
                isize::from_str_radix(n, if hex { 16 } else { 10 })
                    .map(|h| cfg.windows.push(h))
                    .map_err(|_| format!("invalid --window {v:?}"))
            }),
            "--inspect-hwnd" => next(&mut i, a).and_then(|v| {
                v.parse::<isize>()
                    .map(|h| cfg.inspect_hwnd = Some(h))
                    .map_err(|_| format!("invalid --inspect-hwnd {v:?}"))
            }),
            "--server-start" => {
                server_start = true;
                Ok(())
            }
            "--server-stop" => {
                server_stop = true;
                Ok(())
            }
            "--no-overlay" => {
                cfg.use_overlay = false;
                Ok(())
            }
            "--dry-run" => {
                cfg.dry_run = true;
                Ok(())
            }
            "--once" => {
                cfg.once = true;
                Ok(())
            }
            "--doctor" => {
                doctor = true;
                Ok(())
            }
            "--smoke-test" => {
                smoke = true;
                Ok(())
            }
            "--benchmark" => {
                benchmark = true;
                Ok(())
            }
            "--hunt" => next(&mut i, a).map(|v| hunt = Some(v)),
            "--hunt-stop" => next(&mut i, a).map(|v| hunt_stop = Some(v)),
            "--minutes" | "--passes" | "--prompts" | "--yield-after" => next(&mut i, a).and_then(|v| {
                let n = v.parse::<u64>().map_err(|_| format!("invalid {a} {v:?}"))?;
                match a {
                    "--minutes" => hunting.minutes = n.clamp(1, 24 * 60),
                    "--passes" => hunting.passes = n.clamp(1, 100),
                    "--yield-after" => hunting.yield_after = Some(std::time::Duration::from_secs(n)),
                    _ => hunting.prompts = n,
                }
                Ok(())
            }),
            "--no-fix" => {
                hunting.fix = false;
                Ok(())
            }
            "--no-judge" => {
                hunting.judge = false;
                Ok(())
            }
            "--fresh" => {
                hunting.fresh = true;
                Ok(())
            }
            "--pause-while" => next(&mut i, a).map(|v| hunting.pause_while = Some(PathBuf::from(v))),
            "--hunt-dir" => next(&mut i, a).map(|v| hunting.dir = Some(PathBuf::from(v))),
            "--agent" => next(&mut i, a).map(|v| hunting.agent = v),
            "--read-hands" => next(&mut i, a).map(|v| read_hands = Some(PathBuf::from(v))),
            "--render-overlay" => next(&mut i, a).map(|v| render_overlay = Some(PathBuf::from(v))),
            other if other.starts_with('-') => Err(format!("unknown flag {other:?} (try --help)")),
            word => {
                prompt_parts.push(word.to_string());
                Ok(())
            }
        };
        if let Err(e) = parsed {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
        i += 1;
    }

    if !prompt_parts.is_empty() {
        cfg.initial_prompt = Some(prompt_parts.join(" "));
    }

    let res = if let Some(path) = render_overlay {
        overlay::render_preview_png(&path).map(|()| println!("wrote {}", path.display()))
    } else if let Some(what) = hunt_stop {
        clippy_clappy::hunt::stop(&what, &hunting)
    } else if let Some(what) = hunt {
        // What goes to Claude leaves the PC: `--local-only` alone forbids both.
        if cfg.local_only && !cfg.ask_claude {
            (hunting.judge, hunting.fix) = (false, false);
        }
        hunting.model.clone_from(&cfg.escalate_model);
        clippy_clappy::hunt::run(&what, &hunting, &args)
    } else if rpc_mode {
        rpc::run(cfg)
    } else if server_stop {
        engine::stop_local_server()
    } else if server_start {
        engine::start_local_server_detached(cfg.lora.as_deref())
    } else if let Some(dir) = read_hands {
        engine::run_read_hands(&cfg, &dir)
    } else if doctor {
        engine::run_doctor(&cfg)
    } else if benchmark {
        engine::run_benchmark(&cfg)
    } else if smoke {
        engine::run_smoke_test(&cfg)
    } else {
        engine::run(cfg)
    };

    // A window that was just opened is still on its way to the front.
    clippy_clappy::actions::finish_pending_raises(std::time::Duration::from_secs(8));

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

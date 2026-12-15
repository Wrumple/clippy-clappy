//! CLI entrypoint for Clippy Clappy.

use clippy_clappy::capture;
use clippy_clappy::config::{BackendKind, RunConfig, Speed};
use clippy_clappy::{engine, overlay};
use std::path::PathBuf;
use std::process::ExitCode;

fn print_help() {
    println!(
        "\
Clippy Clappy v{} — Fast, model-agnostic, local-first desktop copilot

USAGE:
  clippy-clappy [OPTIONS] [PROMPT...]

MODEL & NETWORK OPTIONS:
  --backend <kind>     auto | local | openai | openrouter | anthropic | gemini | gemini-live | custom
  --model <name>       Model ID (e.g. qwen3-vl, gemma3:12b, gpt-5.4-mini, claude-sonnet-4-6, gemini-3.8-flash, gemini-4-live)
  --endpoint <url>     Custom OpenAI-compatible URL (e.g. http://127.0.0.1:8080)
  --api-key <key>      Override API key (prefer env vars: OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY)
  --local-only         Hard firewall: refuse ALL non-loopback network traffic at the socket layer

SPEED, VISION & VOICE OPTIONS:
  --speed <tier>       fastest (default) | default | deliberate
  --voice / --no-voice Enable or disable live WASAPI mic+speaker (Gemini Live)
  --voice-name <name>  Voice preset for live audio (default: Puck)
  --max-edge <px>      Max frame edge sent to model (default: 1024)
  --jpeg-quality <q>   JPEG quality 30..95 (default: 72)
  --fps <n>            Max live stream FPS (default: 3)
  --monitor <idx>      Monitor index (default: 0)
  --no-ground          Disable automatic UIA/OCR clickable map alongside frames
  --no-overlay         Disable click-through DPI-aware status pill & annotations

SAFETY & CONTROL:
  --private <proc>     Extra process name to black out & block input on (repeatable)
  --dry-run            Plan and show ripples without sending real clicks/keys
  --once               Run the initial prompt once and exit
  --max-steps <n>      Max turns per task in fast-loop mode (default: 24)

DIAGNOSTICS:
  --doctor             Check monitors, local model servers, API keys, and audio
  --smoke-test         Verify live WGC capture, overlay OS window, grounding, and model reply
  --benchmark          Measure local WGC + privacy + downscale + JPEG + grounding latency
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
    let mut render_overlay: Option<PathBuf> = None;
    let mut prompt_parts: Vec<String> = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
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
            "--local-only" => {
                cfg.local_only = true;
                Ok(())
            }
            "--speed" => next(&mut i, a).and_then(|v| {
                cfg.speed =
                    Speed::parse(&v).ok_or_else(|| format!("unknown --speed {v:?}"))?;
                Ok(())
            }),
            "--voice" => {
                cfg.voice = true;
                Ok(())
            }
            "--no-voice" => {
                cfg.voice = false;
                Ok(())
            }
            "--voice-name" => next(&mut i, a).map(|v| cfg.voice_name = v),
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
            "--fps" => next(&mut i, a).and_then(|v| {
                cfg.max_fps = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --fps {v:?}"))?
                    .clamp(1, 10);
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
    } else if doctor {
        engine::run_doctor(&cfg)
    } else if benchmark {
        engine::run_benchmark(&cfg)
    } else if smoke {
        engine::run_smoke_test(&cfg)
    } else {
        engine::run(cfg)
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

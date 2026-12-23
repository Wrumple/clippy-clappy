# Contributing

Thanks for looking. Bug reports with the exact sentence you gave it and what it did are the
most useful thing you can send.

## Build and test

```console
cargo build
cargo test
cargo clippy --all-targets -- -D warnings
```

`cargo test` runs the unit tests: no model, no graphics card, no webcam, nothing on your
screen. CI runs the same three commands.

The scripts in `tests/e2e` drive the real program on the real desktop: windows open and close
while they run, and the chat and vision scenarios need the local model server. Run them by
hand, on a PC you are not typing on. The README lists them.

## Layout

| Path | What |
|---|---|
| `src/main.rs` | The command line |
| `src/engine.rs` | A task from sentence to done: reflexes first, then the model loop |
| `src/planner.rs`, `src/planner.txt` | A task worked out over the window's controls: the loop, its rules, what the model is told |
| `src/reflex.rs`, `src/apps.rs`, `src/wincmd.rs`, `src/controls.rs`, `src/files.rs` | What is settled with no model: open, window controls by name, file search |
| `src/hunt` | `--hunt`: `mod.rs` the loop, `app.rs` the program under test, `see.rs` what its window shows and what there is to try, `check.rs` what counts as a bug, `book.rs` what is remembered, `judge.rs` what Claude is asked, `fix.rs` the agent and its worktree |
| `src/camera.rs` | The camera view and its games |
| `src/providers` | One module per kind of model server |
| `src/capture.rs`, `src/ground.rs`, `src/som.rs` | The screen frame, the controls on it, numbered marks |
| `src/privacy.rs`, `src/gate.rs`, `src/takeover.rs` | Private windows, the questions before a spend or a launch, pausing when you take the mouse |
| `src/transport.rs` | HTTP and TLS, and the `--local-only` rule |
| `src/local_server.rs` | Starting `llama-server` |
| `src/rpc.rs` | The `--rpc` line protocol for another program |

## Rules for a change

- A fix comes with a test that fails without it.
- Unit tests are quick (the whole set runs in under a second) and touch nothing on the screen.
- A change in behaviour bumps the version in `Cargo.toml` and adds a `CHANGELOG.md` entry in
  the same commit. Numbers in the changelog and the README are measured, with what they were
  measured on.
- A change to what is private, what asks first, or what `--local-only` lets through needs its
  reasoning in the pull request.

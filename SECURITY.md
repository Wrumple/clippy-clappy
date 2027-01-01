# Security

## Report a problem

Please report it privately: open the repository's **Security** tab and choose
**Report a vulnerability**. You will get an answer there. Please do not open a public issue for
something that exposes people's private data.

## What counts

Clippy Clappy makes these promises. A way to break one is a security bug:

- With `--local-only`, a connection leaves this PC. Only loopback addresses may be reached, and
  a host name that resolves to another address is refused too.
- A private window (a password manager, the Windows credential prompt, an app named with
  `--private`) reaches a model: its pixels are in a frame, or its text is in a reply.
- A private window is clicked or typed into.
- A task that showed a private window is saved to the playbooks or to the `--record-rl` files.
- A button that spends money (the phrases in `src/gate.rs`) is pressed at all.
- A press on a button that deletes for good (the phrases there too) goes through with no question
  to the person at the PC, or the model answers the question itself.
- A model's request to start a program outside the built-in list runs with no question.
- Input is sent while the session is locked or a full-screen game is in front.
- A move of the real mouse, a real key or a double Esc does not pause or end the task.
- The bundled server launcher starts a `llama-server.exe` from anywhere other than
  `%LOCALAPPDATA%\ClippyClappy\llama`.

## What does not

Clippy Clappy is not a sandbox, and says so. These are known limits, not bugs:

- It works on your real desktop, with your pointer and keyboard, as you. Whatever you can
  click, it can click.
- The model clicking the wrong thing. A small local model does that; see the measured limits
  in the README.
- The model being steered by text it read on the screen.
- With a cloud backend, frames of your screen go to that provider. Private windows are blacked
  out first; everything else on the monitor is in the picture.
- A purchase or delete button worded in a way the question does not recognise. Please open a
  normal issue with the wording, so it can be added.
- Another program on the PC talking to the local model server's port.

## Checking a download

Release zips are built by GitHub Actions from the tagged source and carry a build attestation:

```console
gh attestation verify clippy-clappy-<tag>-x86_64-pc-windows-msvc.zip -R Wrumple/clippy-clappy
```

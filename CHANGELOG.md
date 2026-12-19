# Changelog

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
- **Opened windows come to the front.** Started from Siege Vault, by voice or by the model,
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
"open powershell" / "open cmd" still ask; private apps (Siege Vault, password managers) are
refused; nothing runs while the session is locked or a screen saver is up.

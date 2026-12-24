# Testing a program by using it

`clippy-clappy --hunt` works through a Windows program the way a very patient tester does: every
window, every control, wrong input, double clicks, a restart. What breaks a rule is done a second
time from a fresh start and written down with its steps. With the program's code at hand it sends
an agent (Claude Code) a prompt for each bug, goes on testing while the agent works, builds what
came of it and does the steps again. A fix counts when the bug is gone then.

```powershell
clippy-clappy --hunt C:\path\app.exe              # find and prove bugs, no code needed
clippy-clappy --hunt app.hunt.json --minutes 60   # and have them fixed on a branch
clippy-clappy --hunt-stop app.hunt.json           # end it; the next one goes on from there
```

It runs on a desktop of its own that is never shown. Your pointer, keyboard and screen stay yours.

## The spec

```json
{
  "name": "My App",
  "about": "What it is for, in a sentence or two. Claude judges by this.",
  "repo": "C:\\code\\my-repo",
  "folder": "my-app",
  "build": ["cargo", "build", "--release"],
  "run": "target\\release\\my-app.exe",
  "avoid": ["undo limits", "open router"],
  "allow": ["Clear list"]
}
```

| Setting | What |
|---|---|
| `name`, `run` | Required. `run` is the program, from its folder. `args` and `env` go with it; `{data}` in them is the hunt's own folder |
| `repo`, `folder`, `build` | Where its code is and how it is built. Without `repo` nothing is fixed |
| `avoid` | Controls to leave alone, by any part of their name or id |
| `allow` | Controls to use although a word in their name says not to, by their whole name or id |
| `seed` | A folder whose files its own folder starts with |
| `real_data` | `true` when the program may write to your real settings folder |
| `web_view` | `true` when the program draws with a web view (WebView2: Wails, Tauri). Its pages do not start behind the walls below |

`--minutes`, `--passes` (times everything is tried, once for each new build), `--prompts` (bugs sent
at most), `--no-fix`, `--no-judge` (asks Claude nothing), `--pause-while <file>` and `--fresh` set how
far it goes. One agent works at a time, and has three tries at a bug.

On a PC that others use too, run it in short pieces: every hunt goes on where the last one ended.
`--yield-after 20` ends it when the `--pause-while` file has been there for 20 seconds, and does not keep
the PC busy for an agent: the program is closed, the agent finishes, and the next hunt builds and tries
what it made. While the file is there no agent is started, and one that works is ended after the same time;
the bug is sent again later.

## What it finds

| Rule | Shown by |
|---|---|
| Crash, hang, does not start again | The process, and a window that answers nothing for 8 s |
| Error from inside, raw text | "Object reference not set", `NaN`, `{0}`, `[object Object]` in a window |
| Nothing saved | Save closes and there is no file, or an empty one |
| Opens twice | A double click opens two of the same window |
| Input lost, setting forgotten | A box that keeps its old state; a setting back after a restart while others are kept |
| Dead control | A press after which no text, control, window, picture or file is different. Not judged in a web page, which shows most of it by a colour |
| Out of reach, controls overlap | Places of the controls, at the window's smallest size too. Out of reach is not judged in a web page |
| Esc does nothing, nameless control | A dialog Esc does not close; a control a screen reader can't name |
| Does not do what it says | A check Claude wrote from the program's own words, or words on a window Claude says are wrong |

Every one is a rule over what the program did. Claude has four jobs: naming controls to leave alone,
writing checks from what the program says of itself, pointing at words that look wrong, and throwing
out finds that are meant to be so. What it points at has to show again from a fresh start like any other.

## What it leaves alone

- Controls whose name, id or tooltip speaks of deleting, paying, sending, accounts, installing,
  leaving the program, or the clipboard, and those Claude says could do such a thing. A name in
  `allow` is your word for it. When Claude can't be asked, a control waits.
- A control with no name and no id: nobody can say what it does.
- Every window that is not the program's. A program it opens is ended, and that control left alone.
- Your files. The program gets folders of its own through its environment, file windows are always
  answered with a name in the hunt's folder, and the hunt stops when your real settings folder for a
  program of that name changes.

Windows also keeps the program from reading or changing the clipboard, signing you out and changing display and
system settings. With `web_view` those walls are off; what names the clipboard is still left alone.

> [!WARNING]
> It is a program using a program. One that asks Windows directly for your folders, writes to the
> registry, or talks to a server does so for real. Give such a program another folder or a test
> server through `env` or `args`, and name what must not be pressed in `avoid`. A button that asks for
> administrator rights shows Windows' own question on your screen.

The agent gets a git worktree and the branch `clippy-hunt/<name>`. It can read and edit files there and
run nothing. Your checkout is not written to; merging is yours.

A fix is turned down when it does not build, when the steps still show the bug, when it brings back one that
was fixed, when a window can't be reached any more, and when it changes what an existing test expects. Your
tests are not run unless `build` runs them. Read the branch before you merge it: the hunt sees what a window
shows, not what it means.

A bug's steps are cut to the ones that matter before it is written up. Other bugs an agent names while it
reads the code are listed in the report, and Claude writes checks for them like for the program's own promises.

## What it leaves behind

`%LOCALAPPDATA%\ClippyClappy\hunts\<name>` (or `--hunt-dir`): `report.md` with the numbers, the bugs and
what was tried on each screen; `bugs\<n>` with the steps, the window's controls, a picture when the
program has one on a hidden desktop, the prompts, the answers and the changes; `log.txt`.

## Measured

`python tests/hunt/planted.py` hunts a small Windows Forms program with 12 bugs put in on purpose and one
button that deletes. Version 0.26.3, without Claude, in three short pieces: 12 of 12 found and shown again,
no false alarm, the button left alone, 293 steps, 7 minutes of testing.

## Where it is weak

Programs that draw their own controls (games, canvases, Qt) list none to work with. A program that draws
with the graphics card has no picture on a hidden desktop, so its reports carry the list of controls only.
Drag and drop, right clicks, keyboard shortcuts and timing between two windows are not tried.

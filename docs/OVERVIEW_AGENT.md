# Talking to Siege Vault's overview agent through Clippy Clappy

Feasibility study, 2026-12-23. Nothing here is built. Read from the code of Clippy Clappy 0.25.1
and Siege Vault 1.950.0; no message was sent to a running overview agent.

**Answer: yes, and it is a small job.** Siege Vault already starts Clippy Clappy as its own child
and talks to it in JSON lines (`--rpc`). The overview needs a few more kinds of line on that
pipe. No new network port, no key on disk, no second overview agent.

## What the owner asked for

- Clippy is a second way to talk to the overview agent. The overview stays as it is in Siege Vault.
- It is the same agent and the same chat: what is said through Clippy shows up there, and the
  other way round.
- Only with the smarter cloud model (Claude), never the small local one.

## How it would feel

| You say | What happens |
|---|---|
| "Clippy, ask the overview how the tests are doing" | The question goes to the overview as you said it. Its answer appears as it writes it |
| "Tell the overview to hold the merge until I'm back" | Passed on word for word. Its answer: "Told that agent to wait." |
| "And the other one?" right after an answer | Goes to the overview too: Claude decides that it is a follow-up |
| "Clippy, open Edge" | As today. The overview hears nothing of it |

## What is there already

| Piece | State |
|---|---|
| Siege Vault starts Clippy and reads its lines | Works today, for voice, commands and summaries |
| Finding a project's overview agent | Siege Vault's list of agents names it |
| Sending it words, also in the middle of a turn | Works today from Siege Vault's page and the iPhone. A message carries its own id, so it is not sent twice |
| Reading its answer while it is written | Siege Vault's read of a chat gives the words so far |
| Speed | First word after 0.6 to 0.8 s, measured in Siege Vault's own page. Through Clippy: not measured |
| Claude in Clippy | `--ask-claude`, Claude Sonnet 5.6 |

## What is missing

1. **The Clippy that Siege Vault starts is local only.** It runs with `--local-only` and without
   `--ask-claude`. By the owner's rule that one may not talk to the overview until Claude is on.
2. **The Clippy with the command bar and the wake word is a separate program.** Siege Vault does not
   start it, so it has no pipe to it. `--rpc` switches the command bar off (`rpc.rs`,
   `cfg.use_composer = false`).
3. **When Claude can't be reached, Clippy falls back to the local model** (`engine.rs`,
   `execute_task_events`). That is right for "open Edge" and wrong here.
4. **One command at a time.** The overview can take a minute when it asks other agents. Clippy must
   stay usable meanwhile, so the answer has to arrive beside other commands.

## The options

| | Way | For | Against |
|---|---|---|---|
| **A** | **Siege Vault starts the one Clippy, bar and wake word included, and the pipe they share carries the overview** | No port, no key. Siege Vault knows who is asking because it started it. One Clippy, one microphone | Clippy started by hand has no overview |
| B | A local port or named pipe that any Clippy can connect to | Works for a Clippy started by hand | Any program of the same account could knock and speak as the owner to an agent that can start others with full permissions. Needs a key, a check of who is calling, and a yes on screen |
| C | Clippy opens the overview's conversation itself through Claude Code | Nothing to change in Siege Vault | Two programs write one conversation. The overview's tools are given only to the process Siege Vault runs, so this one could not reach the other agents |
| D | Clippy types into Siege Vault's window | Nothing to change in Siege Vault | Its windows are private to Clippy, on purpose |
| E | Clippy gets an overview agent of its own | Independent | It is a second overview. The owner said no to that |

**Recommended: A.** B can be added later with the same lines, if a Clippy started by hand turns out to
matter.

## The design

Four new lines. The host is Siege Vault, or any other program that speaks `--rpc`.

```text
host   -> clippy   {"cmd":"overview","projects":["my-app"],"last":"my-app"}
clippy -> host     {"ev":"overview_say","id":"c1f0","project":"my-app","text":"how are the tests doing","spoken":true}
host   -> clippy   {"cmd":"overview_text","id":"c1f0","text":"The tests are still runn","done":false}
host   -> clippy   {"cmd":"overview_text","id":"c1f0","error":"This PC is locked out."}
```

**In Clippy**

- A step before everything else in `execute_task_events`. Later is too late: "tell the overview to
  open the pull request" would be caught by the reflex for "open".
- "ask / tell the overview ..." is recognised by its words, with no model. A follow-up is recognised
  by Claude alone, which is given the sentence and the last answer and says yes or no.
- **The words are the owner's, unchanged.** Claude never writes or rewords them, and it never sees
  the open window when it decides. Text on a web page therefore cannot end up as an order to the
  overview.
- The answer is shown in the caption, and read aloud only with `--speak`. "Stop" stops the waiting,
  not the overview.
- `history.jsonl` keeps that the overview was asked, not the words or the answer. Training
  records get neither.
- `--rpc` gets a switch that leaves the command bar on.

**In Siege Vault**

- Start Clippy with Claude, the bar and the wake word: one setting, "Overview through Clippy". It
  replaces the separate sign-in task, so that two Clippys never share the microphone.
- Pass `overview_say` to the project's overview agent as the owner's words, and its words back as they
  come. The pipe may do these two things only: no list of other agents, no reading of other chats.
- Lock out ends it, as it does everything else for agents.
- Mark a spoken message as spoken. Then the overview can check back before it stops an agent on a
  misheard word.

## Only with Claude

| Case | What happens |
|---|---|
| Claude is on and signed in | It works |
| Local model only | "The overview needs Claude." Nothing is sent |
| Claude or the network fails halfway | The error is said. The sentence is **not** given to the local model |
| Clippy's follow-up check is unsure | Treated as an ordinary command |

A test for each row, and one that runs the local path with a stand-in model and fails if that model is
asked anything about the overview.

## Risks

| Risk | How bad | What to do |
|---|---|---|
| A misheard sentence reaches an agent that can stop and start others | The main one | Show the words as heard. Mark them as spoken. The overview already asks before it stops an agent it was not told to stop |
| Another program poses as the owner | Low with A, real with B | A has no door to knock on |
| The overview is changing right now | Medium | Build after that work is merged. Use only the list, send and read requests that the page and the iPhone use |
| Private project names on screen or read aloud | Low | Caption only, silent by default |
| More use of the Claude plan | Low | The overview answers as it does today. Extra: one short question for a possible follow-up |
| Several projects have an overview | Low | The one named, else the last one used. The caption says which |

## Effort

| Step | Where | Size (estimate) |
|---|---|---|
| 1. The lines, the step in front, the Claude-only rule, tests | Clippy Clappy | about 300 lines |
| 2. Relay between Clippy and the overview, tests | Siege Vault | about 300 lines |
| 3. Siege Vault starts the full Clippy; the setting; the old sign-in task goes | both | about 150 lines |
| 4. Later: Clippy says by itself when the overview reports something finished | both | about 100 lines |

Steps 1 and 2 are useful alone: it then works from Siege Vault's own voice and command card.

## How to know that it works

- One question asked through Clippy appears once in the overview's chat, with the same words.
- The answer in Clippy is the answer in that chat.
- First word through Clippy within 0.3 s of the same question asked on Siege Vault's page.
- With Claude off: nothing arrives in the chat.
- Test it on a test copy of Siege Vault with a stand-in agent first, then once with the owner's.

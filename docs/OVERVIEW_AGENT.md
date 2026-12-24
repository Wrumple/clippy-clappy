# Talking to an overview agent through Clippy Clappy

Some programs that run Clippy Clappy have an *overview agent*: one AI chat that knows what the user's
other coding agents are doing and passes messages on to them. Siege Vault
has one. Since 0.27.0 Clippy is a second way to talk to it. It stays the program's own agent and its
own chat: Clippy hands over words and shows the answer.

## What you can say

| You say | What happens |
|---|---|
| "Ask the overview how the tests are doing" | It gets "how the tests are doing". Its answer shows as it writes it |
| "Tell the overview to hold the merge until I'm back" | It gets "hold the merge until I'm back" |
| "Tell the content overview ..." | The overview agent of the project "content" |
| "What does the overview say about the release?" | It gets the whole question |
| "And the other one?" within three minutes of an answer | Claude says whether that is for the overview |
| "Ask the overview" | "What should I tell it?", and the next sentence goes to it |

In Siege Vault this works in Click to Do, typed or with **Talk**, and in Tools › Clippy Clappy. What is
written in the box under an answer goes to the overview too. A Clippy started by hand has nobody to
pass words to, and says so.

## Three rules

1. **The words are the user's.** No model writes or changes one, and nothing read off a window goes along.
   Text on a web page can't become an order to the overview.
2. **Never the local model.** A sentence is the overview's by its own words, or by Claude's yes. Without
   Claude Code on the PC there is no link.
3. **What fails says so.** The sentence is not tried as a command instead.

`--local-only` stays as it is for everything else. For a possible follow-up, the sentence and the end of the
last answer go to Claude.

## The lines (`--rpc`)

```text
clippy -> host     {"ev":"ready", ..., "overview":true}                 Claude Code is on this PC
host   -> clippy   {"cmd":"overview","on":true}                         there is an overview agent here
clippy -> host     {"ev":"overview_say","id":"clippy-19a","project":"","text":"how are the tests doing","spoken":false}
host   -> clippy   {"cmd":"overview_text","id":"clippy-19a","project":"my-app","text":"The tests are"}
host   -> clippy   {"cmd":"overview_text","id":"clippy-19a","project":"my-app","text":"The tests are through.","done":true}
host   -> clippy   {"cmd":"overview_text","id":"clippy-19a","error":"This PC is locked out."}
```

- `text` in an `overview_text` is all of the answer so far. Clippy shows what is new of it as `token`s, then the
  whole as a `reply` with `"tier":"overview"`.
- The first `overview_text` (its `text` may be empty) has to come within 12 s: it says that the host has
  the words. After that the overview may take up to 15 minutes.
- `project` is a name as it was said, or empty: the host knows which overview agents there are.
- `{"cmd":"send","text":"...","to":"overview","project":"my-app"}` is for the overview whatever it says: for a box
  under its answer.
- `{"cmd":"stop"}` ends the waiting. The overview goes on.

## Why this way

| Way | Why not |
|---|---|
| A port or a named pipe that any Clippy can connect to | Any program of the same account could speak as the user to an agent that starts others with full permissions |
| Clippy opens the overview's conversation itself | Two programs would write one conversation, and its tools belong to the host's process |
| Clippy types into the host's window | Such windows are private to Clippy, on purpose |
| An overview agent of Clippy's own | It would be a second one |

Over the pipe the host started Clippy with, the host knows who speaks, and there is no door to knock on.

## Checking it

`cargo test` has the sentences, the follow-ups and the waiting. `python tests/e2e/e2e_overview.py --exe
target/release/clippy-clappy.exe` puts the real program and the real Claude in front of a stand-in
overview agent, with nothing on the screen.

"""The overview agent through Clippy, end to end: the real program over --rpc, the real Claude for what is a
follow-up, and this script as the host with a stand-in overview agent that answers "heard: <words>".

    python tests/e2e/e2e_overview.py --exe target/release/clippy-clappy.exe

Nothing opens, nothing is clicked, no window shows. It runs with a data folder of its own: no local model is
there, so a sentence that would go to one fails here.
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time

# (what is typed, the words the overview agent has to get; None: none of its business)
TALK = [
    ("ask the overview how the tests are doing", "how the tests are doing"),
    ("and which one of them takes the longest?", "and which one of them takes the longest?"),
    ("what time is it", None),
    ("tell the overview to hold the merge until I'm back", "hold the merge until I'm back"),
    ("and which day is the release? It is in notes.md.", "and which day is the release? It is in notes.md."),
    ("ask the overview", None),
    ("is the recorder done?", "is the recorder done?"),
]


class Host:
    def __init__(self, exe, on=True):
        env = dict(os.environ, LOCALAPPDATA=tempfile.mkdtemp(prefix="clippy-overview-"))
        flags = ["--rpc", "--local-only", "--no-overlay", "--no-composer", "--no-speak"]
        self.p = subprocess.Popen([exe, *flags], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  env=env, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW)
        self.lines, self.got = queue.Queue(), []
        threading.Thread(target=self.read, daemon=True).start()
        self.ready = self.until({"ready"}, 20)[-1]
        if on:
            self.tell({"cmd": "overview", "on": True})

    def read(self):
        for line in self.p.stdout:
            self.lines.put(json.loads(line))

    def tell(self, o):
        self.p.stdin.write(json.dumps(o) + "\n")
        self.p.stdin.flush()

    def until(self, names, wait):
        seen, end = [], time.time() + wait
        while time.time() < end:
            try:
                ev = self.lines.get(timeout=0.2)
            except queue.Empty:
                continue
            seen.append(ev)
            if ev["ev"] == "overview_say":
                self.answer(ev)
            if ev["ev"] in names:
                return seen
        raise SystemExit(f"FAIL nothing of {names} within {wait} s: {seen}")

    def answer(self, ev):
        self.got.append(ev["text"])
        whole = "heard: " + ev["text"]
        for part in ("", whole[:9], whole):
            self.tell({"cmd": "overview_text", "id": ev["id"], "project": "content", "text": part})
            time.sleep(0.05)
        self.tell({"cmd": "overview_text", "id": ev["id"], "project": "content", "text": whole, "done": True})

    def say(self, text):
        self.got.clear()
        t0 = time.time()
        self.tell({"cmd": "send", "text": text})
        evs = self.until({"done", "error"}, 60)
        return list(self.got), evs, time.time() - t0

    def end(self):
        self.tell({"cmd": "quit"})
        try:
            self.p.wait(5)
        except subprocess.TimeoutExpired:
            self.p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="target/debug/clippy-clappy.exe")
    exe = os.path.abspath(ap.parse_args().exe)
    bad = 0

    def check(ok, what):
        nonlocal bad
        bad += not ok
        print(("ok    " if ok else "FAIL  ") + what)

    h = Host(exe)
    check(h.ready.get("overview") is True, f"{h.ready['version']} says it can speak to an overview agent")
    for text, want in TALK:
        got, evs, s = h.say(text)
        reply = " / ".join(e["text"] for e in evs if e["ev"] in ("reply", "error", "blocked"))
        right = got == ([want] if want else [])
        if want and right:
            shown = "".join(e["text"] for e in evs if e["ev"] == "token")
            right = reply == shown == "heard: " + want
        check(right, f"{s:4.1f} s  {text!r} -> {got} | {reply}")
    h.end()

    off = Host(exe, on=False)
    got, evs, _ = off.say("ask the overview how the tests are doing")
    check(not got and evs[-1]["ev"] == "error" and not any(e["ev"] == "action" for e in evs), f"without a host's word: {evs[-1]}")
    off.end()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

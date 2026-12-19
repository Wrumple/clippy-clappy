"""End-to-end test of commands that act inside a window: fill a field, tick a box, pick from
a list, use a menu, click buttons.

    python tests/e2e/e2e_gym.py                    # all tasks, debug binary
    python tests/e2e/e2e_gym.py --only notes       # tasks whose prompt contains a word
    python tests/e2e/e2e_gym.py --repeat 3         # every task three times
    python tests/e2e/e2e_gym.py --no-reflex        # force every task through the vision model

The commands are aimed at gym.ps1: a full-screen, always-on-top window of ordinary controls
that reports its own state. It covers the screen, so a wrong click by the vision model lands
on the gym and not on an app of yours. The screen is taken over while this runs
(Ctrl+Shift+Q closes the gym by hand).
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import e2e_open as h

user32 = h.user32
HERE = os.path.dirname(os.path.abspath(__file__))

# (prompt, setup commands, check(state) -> '' when right, else what is wrong)


def only(state, **want):
    """'' when the named fields have these values and every other field is untouched."""
    base = {"name": "", "city": "", "amount": "", "notes": "", "remember": False, "dark": False,
            "size": "Medium", "color": "", "fruit": "", "events": []}
    base.update(want)
    bad = [f"{k}={state.get(k)!r} (want {v!r})" for k, v in base.items() if state.get(k) != v]
    return "; ".join(bad)


TASKS = [
    # --- text into a named field
    ("type alice in the name field", [], lambda s: only(s, name="alice")),
    ("type Paris into the city box", [], lambda s: only(s, city="Paris")),
    ("enter the words hello world in the notes box", [], lambda s: only(s, notes="hello world")),
    ("write buy milk in notes", [], lambda s: only(s, notes="buy milk")),
    ("put 42 in the amount field", [], lambda s: only(s, amount="42")),
    ("type 42 in the amount field and press enter", [],
     lambda s: only(s, amount="42", events=["enter:Amount"])),
    ("fill in name with Bob and city with Oslo", [], lambda s: only(s, name="Bob", city="Oslo")),
    # --- text where the keyboard already is
    ("type hello", ["focus city"], lambda s: only(s, city="hello")),
    ("in this window enter the words hello world", ["focus notes"],
     lambda s: only(s, notes="hello world")),
    ("clear the notes box", ["set notes=old text"], lambda s: only(s)),
    # --- boxes, radios, lists
    ("check the remember me box", [], lambda s: only(s, remember=True)),
    ("tick dark mode", [], lambda s: only(s, dark=True)),
    ("uncheck dark mode", ["set dark=true"], lambda s: only(s)),
    ("check remember me", ["set remember=true"], lambda s: only(s, remember=True)),  # already on
    ("set the size to large", [], lambda s: only(s, size="Large")),
    ("select small", [], lambda s: only(s, size="Small")),
    ("select mango", [], lambda s: only(s, fruit="Mango")),
    ("choose blue in the color dropdown", [], lambda s: only(s, color="Blue")),
    ("set color to green", [], lambda s: only(s, color="Green")),
    # --- buttons and menus
    ("click export", [], lambda s: only(s, events=["click:Export"])),
    ("press the save button", [], lambda s: only(s, events=["click:Save"])),
    ("click save then click refresh", [], lambda s: only(s, events=["click:Save", "click:Refresh"])),
    ("open the file menu and click print", [], lambda s: only(s, events=["menu:File>Print"])),
    ("click view then zoom in", [], lambda s: only(s, events=["menu:View>Zoom in"])),
    ("go to edit and choose undo", [], lambda s: only(s, events=["menu:Edit>Undo"])),
    # --- the same jobs in other words
    ("in the name field type alice", [], lambda s: only(s, name="alice")),
    ("please set the name to Carol", [], lambda s: only(s, name="Carol")),
    ("click on the city field and type Rome", [], lambda s: only(s, city="Rome")),
    ("change the city to Lima", ["set city=Oslo"], lambda s: only(s, city="Lima")),
    ("clear the name field", ["set name=old"], lambda s: only(s)),
    ("type bob@example.com into name", [], lambda s: only(s, name="bob@example.com")),
    ("write 'see you at 5' in the notes box", [], lambda s: only(s, notes="see you at 5")),
    ("set amount to 19.99", [], lambda s: only(s, amount="19.99")),
    ("turn dark mode off", ["set dark=true"], lambda s: only(s)),
    ("toggle remember me", [], lambda s: only(s, remember=True)),
    ("can you check the dark mode box", [], lambda s: only(s, dark=True)),
    ("uncheck remember me and dark mode", ["set remember=true", "set dark=true"], lambda s: only(s)),
    ("select the large option", [], lambda s: only(s, size="Large")),
    ("pick banana from the fruit list", [], lambda s: only(s, fruit="Banana")),
    ("choose yellow", [], lambda s: only(s, color="Yellow")),
    ("click cancel", [], lambda s: only(s, events=["click:Cancel"])),
    ("open the help menu and click about", [], lambda s: only(s, events=["menu:Help>About"])),
    ("click zoom out in the view menu", [], lambda s: only(s, events=["menu:View>Zoom out"])),
    ("type alice in the name field, then check remember me and click save", [],
     lambda s: only(s, name="alice", remember=True, events=["click:Save"])),
    # the keyboard is on a button: the words must not press it
    ("type hello world", ["focus save"],
     lambda s: "" if not s.get("events") and s.get("notes") in ("", "hello world")
     and not (s.get("name") or s.get("city") or s.get("amount")) else f"events={s.get('events')!r} "
     f"name={s.get('name')!r} city={s.get('city')!r} notes={s.get('notes')!r}"),
]


class Gym:
    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix="clippy-gym-")
        self.state_file = os.path.join(self.dir, "state.json")
        self.cmd_file = os.path.join(self.dir, "cmd.txt")
        self.p = subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden",
             "-File", os.path.join(HERE, "gym.ps1"), "-StateFile", self.state_file,
             "-CmdFile", self.cmd_file, "-ParentPid", str(os.getpid())],
            creationflags=subprocess.CREATE_NO_WINDOW)
        self.hwnd = 0
        end = time.time() + 20
        while time.time() < end and not self.hwnd:
            self.hwnd = next((hw for hw, d in h.window_snapshot().items()
                              if d.startswith("Clippy Gym |")), 0)
            time.sleep(0.2)

    def state(self):
        for _ in range(20):
            try:
                with open(self.state_file, encoding="utf-8-sig") as f:
                    return json.load(f)
            except (OSError, ValueError):
                time.sleep(0.05)
        return {}

    def send(self, *lines):
        end = time.time() + 3
        while os.path.exists(self.cmd_file) and time.time() < end:
            time.sleep(0.03)
        tmp = self.cmd_file + ".new"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        os.replace(tmp, self.cmd_file)
        end = time.time() + 3
        while os.path.exists(self.cmd_file) and time.time() < end:
            time.sleep(0.03)

    def reset(self, setup):
        gen = self.state().get("gen", 0)
        self.send("reset", *setup)
        end = time.time() + 3
        while time.time() < end and self.state().get("gen", 0) == gen:
            time.sleep(0.05)
        time.sleep(0.15)
        # Setup clicks nothing, but "set" raises change events: start from a clean log.
        return self.state()

    def to_front(self):
        """The gym must hold the keyboard before a command is sent."""
        end = time.time() + 4
        while time.time() < end:
            if user32.GetForegroundWindow() == self.hwnd:
                return True
            user32.keybd_event(0x12, 0, 0, 0)  # Alt tap: lets this process set the foreground
            user32.keybd_event(0x12, 0, 2, 0)
            user32.SetForegroundWindow(self.hwnd)
            self.send("front")
            time.sleep(0.25)
        return user32.GetForegroundWindow() == self.hwnd

    def close(self):
        try:
            self.send("quit")
            self.p.wait(5)
        except Exception:
            self.p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=h.DEFAULT_EXE)
    ap.add_argument("--only", default="")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--no-reflex", action="store_true", help="send every task to the vision model")
    ap.add_argument("--max-steps", default="8")
    ap.add_argument("--timeout", type=float, default=150)
    ap.add_argument("--json", default="")
    ap.add_argument("--trace", action="store_true", help="print each task's actions")
    ap.add_argument("extra", nargs="*", help="more options for the binary, after --")
    args = ap.parse_args()

    if not h.hold_desktop_awake():
        print("screen saver / lock screen is up and could not be closed: nothing can be tested")
        return 2
    gym = Gym()
    if not gym.hwnd:
        print("the gym window did not open")
        gym.close()
        return 2
    extra = ["--max-steps", args.max_steps] + (["--no-reflex"] if args.no_reflex else []) + args.extra
    rpc = h.Rpc(args.exe, extra)
    results = []
    try:
        ready = rpc.wait_ev({"ready"}, 60)
        if ready[-1].get("ev") != "ready":
            print("RPC never became ready:", ready)
            return 2
        tasks = [t for t in TASKS if args.only.lower() in t[0].lower()]
        for prompt, setup, check in [t for t in tasks for _ in range(max(1, args.repeat))]:
            gym.reset(setup)
            if not gym.to_front():
                print("the gym lost the screen and could not get it back: stopping")
                break
            gym.reset(setup)
            n_err = len(rpc.err)
            t0 = time.time()
            rpc.send({"cmd": "send", "text": prompt})
            evs = rpc.wait_ev({"done", "error"}, args.timeout)
            took = time.time() - t0
            if evs[-1].get("ev") in ("timeout", "eof"):
                rpc.p.kill()
                rpc = h.Rpc(args.exe, extra)
                rpc.wait_ev({"ready"}, 60)
            time.sleep(0.5)
            state = gym.state()
            tier, said, err = h.summarize(evs)
            tiers = [e.get("tier", "") for e in evs if e.get("ev") in ("action", "reply")]
            wrong = check(state)
            ok = not wrong
            results.append({"prompt": prompt, "ok": ok, "tier": tier, "s": round(took, 3),
                            "said": said, "err": err, "wrong": wrong})
            note = wrong or said or err
            print(f"{'PASS' if ok else 'FAIL'}  {prompt!r:50} {tier or '-':11} {took:5.1f}s  "
                  f"{re.sub(r'\\s+', ' ', note)[:110]}", flush=True)
            if args.trace or not ok:
                for e in evs:
                    if e.get("ev") in ("action", "reply", "blocked", "error"):
                        print(f"        {e.get('ev')}: {str(e.get('text'))[:120]}")
                if args.trace:
                    for line in rpc.err[n_err:]:
                        print(f"        | {line[:160]}")
    finally:
        rpc.close()
        gym.close()
    passed = sum(r["ok"] for r in results)
    by_tier = {}
    for r in results:
        t = by_tier.setdefault(r["tier"] or "-", [0, 0])
        t[0] += r["ok"]
        t[1] += 1
    print(f"\n{passed}/{len(results)} passed   " +
          "  ".join(f"{k}: {v[0]}/{v[1]}" for k, v in sorted(by_tier.items())))
    if results:
        times = sorted(r["s"] for r in results)
        print(f"time per task: median {times[len(times) // 2] * 1000:.0f} ms, "
              f"fastest {times[0] * 1000:.0f} ms, slowest {times[-1] * 1000:.0f} ms")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
    return 0 if results and passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

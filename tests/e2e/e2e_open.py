"""End-to-end test of "open ..." commands against the real binary.

Drives `clippy-clappy --rpc` over NDJSON, sends each prompt, then checks that a new
top-level window really appeared (title or process matches) and closes only that window.

    python tests/e2e/e2e_open.py                 # default cases, debug binary
    python tests/e2e/e2e_open.py --exe <path>    # another binary
    python tests/e2e/e2e_open.py --only notepad  # cases whose prompt contains a word
    python tests/e2e/e2e_open.py --once          # one process per prompt (`--once`)

A case is (prompt, expect) where expect is a regex matched against "title | process" of
windows that were not there before, or None when the prompt must be refused / report a
failure (nothing may open and the reply may not claim success).
"""

import argparse
import ctypes
import ctypes.wintypes as wt
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time

import notepad_guard

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
dwmapi = ctypes.windll.dwmapi
user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
kernel32.OpenProcess.restype = wt.HANDLE
kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
kernel32.QueryFullProcessImageNameW.argtypes = [
    wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD)]
kernel32.CloseHandle.argtypes = [wt.HANDLE]
user32.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]

WM_CLOSE = 0x0010
WM_COMMAND = 0x0111
IDNO = 7
CONFIRM_TITLE = "Clippy Clappy"

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_EXE = os.path.join(REPO, "target", "debug", "clippy-clappy.exe")

# (prompt, expected new window regex | None for "must not claim success")
# Not in the default list: Task Manager, On-Screen Keyboard, Magnifier, Registry Editor. They
# run elevated or with UIAccess, so this script cannot close them again. Try one by hand:
#   python tests/e2e/e2e_open.py --prompt "open task manager=>task manager"
CASES = [
    # --- exact names the reflex table already knows
    ("open notepad", r"notepad"),
    ("open calculator", r"calculator"),
    ("open settings", r"settings"),
    ("open file explorer", r"explorer\.exe"),
    ("open downloads", r"downloads"),
    ("open paint", r"paint"),
    ("open terminal", r"windowsterminal|terminal"),
    ("open snipping tool", r"snipping|screenclip|screensketch"),
    ("open clock", r"clock|alarms"),
    # --- the way people actually say it
    ("open the calculator", r"calculator"),
    ("open up notepad", r"notepad"),
    ("Open Notepad.", r"notepad"),
    ("can you open notepad for me", r"notepad"),
    ("open my downloads folder", r"downloads"),
    ("open the documents folder", r"documents"),
    ("launch the terminal", r"windowsterminal|terminal"),
    ("start paint", r"paint"),
    ("run notepad", r"notepad"),
    ("pull up the calculator", r"calculator"),
    ("open notepad app", r"notepad"),
    ("open the settings app", r"settings"),
    ("open a new notepad window", r"notepad"),
    ("show me my downloads", r"downloads"),
    # --- installed apps that are not in the built-in table
    ("open control panel", r"control panel"),
    ("open sticky notes", r"sticky notes"),
    ("open character map", r"character map|charmap"),
    ("open media player", r"media player"),
    ("open sound recorder", r"sound recorder"),
    ("open camera", r"camera"),
    ("open wordpad", None),  # not installed on Windows 11 24H2+
    ("open 7-zip", r"7-zip"),
    ("open 7zip", r"7-zip"),
    ("open git gui", r"git gui"),
    ("open kicad", r"kicad"),
    ("open openscad", r"openscad"),
    ("open system information", r"system information"),
    ("open edge", r"edge"),
    ("open my browser", r"edge|chrome|firefox|brave"),
    ("open bluetooth settings", r"settings"),
    ("go to display settings", r"settings"),
    ("open my pictures folder", r"pictures"),
    ("open recycle bin", r"recycle bin"),
    # --- refused or unclear: must say so, never "Opened X"
    ("open git", None),          # Git Bash / Git CMD / Git GUI: asks which
    ("open siege vault", None),  # private app
    # --- not installed: must say so, never "Opened X"
    ("open chrome", None),
    ("open firefox", None),
    ("open obsidian", None),
    ("open photoshop", None),
    # --- web
    ("open example.com", r"example domain"),
    ("go to example.org", r"example domain"),
]


def window_snapshot():
    """Visible, uncloaked top-level windows: {hwnd: 'title | process.exe'}."""
    out = {}

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def cb(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        cloaked = wt.DWORD(0)
        dwmapi.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(cloaked), 4)
        if cloaked.value:
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        title = buf.value
        pid = wt.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        proc = ""
        h = kernel32.OpenProcess(0x1000, False, pid.value)
        if h:
            pbuf = ctypes.create_unicode_buffer(520)
            size = wt.DWORD(520)
            if kernel32.QueryFullProcessImageNameW(h, 0, pbuf, ctypes.byref(size)):
                proc = os.path.basename(pbuf.value)
            kernel32.CloseHandle(h)
        if title or proc:
            out[hwnd] = f"{title} | {proc}"
        return True

    user32.EnumWindows(cb, 0)
    return out


def window_pids(snapshot):
    pids = set()
    for hwnd in snapshot:
        pid = wt.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        pids.add(pid.value)
    return pids


def hold_desktop_awake():
    """Clippy Clappy refuses input while a screen saver runs. Close a running (non-secure)
    saver the documented way and keep it from starting again while the tests run."""
    running = wt.BOOL(0)
    user32.SystemParametersInfoW(0x0072, 0, ctypes.byref(running), 0)  # SPI_GETSCREENSAVERRUNNING
    if running.value:
        user32.OpenDesktopW.restype = wt.HANDLE
        user32.OpenDesktopW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.BOOL, wt.DWORD]
        hdesk = user32.OpenDesktopW("Screen-saver", 0, False, 0x0001 | 0x0080)
        if hdesk:
            @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
            def close_cb(hwnd, _):
                user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
                return True

            user32.EnumDesktopWindows.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.LPARAM]
            user32.EnumDesktopWindows(hdesk, close_cb, 0)
            user32.CloseDesktop.argtypes = [wt.HANDLE]
            user32.CloseDesktop(hdesk)
        for _ in range(40):
            user32.SystemParametersInfoW(0x0072, 0, ctypes.byref(running), 0)
            if not running.value:
                break
            time.sleep(0.1)
    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED: cleared when this process exits.
    kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)
    return not running.value


def dismiss_confirm_dialogs():
    """Answer No on any Clippy Clappy confirm box so a gated launch can't hang the run."""
    hit = []
    for hwnd, desc in window_snapshot().items():
        if desc.startswith(CONFIRM_TITLE) and "Confirm" in desc:
            user32.PostMessageW(hwnd, WM_COMMAND, IDNO, 0)
            hit.append(desc)
    return hit


class Rpc:
    def __init__(self, exe, extra):
        self.p = subprocess.Popen(
            [os.path.abspath(exe), "--rpc", "--local-only", "--no-overlay", "--no-playbooks", *extra],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW)
        self.q = queue.Queue()
        self.err = []
        threading.Thread(target=self._pump, daemon=True).start()
        threading.Thread(target=self._pump_err, daemon=True).start()

    def _pump(self):
        for line in self.p.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                self.q.put(json.loads(line))
            except ValueError:
                self.q.put({"ev": "garbage", "text": line})
        self.q.put({"ev": "eof"})

    def _pump_err(self):
        for line in self.p.stderr:
            self.err.append(line.rstrip())

    def wait_ev(self, names, timeout):
        seen = []
        end = time.time() + timeout
        while time.time() < end:
            try:
                ev = self.q.get(timeout=0.25)
            except queue.Empty:
                dismissed = dismiss_confirm_dialogs()
                if dismissed:
                    seen.append({"ev": "confirm_dialog", "text": dismissed[0]})
                continue
            seen.append(ev)
            if ev.get("ev") in names or ev.get("ev") == "eof":
                return seen
        seen.append({"ev": "timeout"})
        return seen

    def send(self, obj):
        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()

    def close(self):
        try:
            self.send({"cmd": "quit"})
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def run_once(exe, prompt, extra, timeout):
    """`--once` mode: one process per prompt. Returns synthetic events."""
    t0 = time.time()
    try:
        r = subprocess.run(
            [os.path.abspath(exe), "--local-only", "--no-overlay", "--no-playbooks", "--once", *extra, "--", prompt],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, creationflags=subprocess.CREATE_NO_WINDOW)
    except subprocess.TimeoutExpired:
        return [{"ev": "timeout"}]
    ms = int((time.time() - t0) * 1000)
    evs = []
    for line in (r.stdout + "\n" + r.stderr).splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("[reflex"):
            evs.append({"ev": "action", "tier": "reflex", "text": line, "ms": ms})
        elif line.startswith("error:"):
            evs.append({"ev": "error", "text": line})
        else:
            evs.append({"ev": "note", "text": line})
    evs.append({"ev": "done" if r.returncode == 0 else "exit", "code": r.returncode})
    return evs


def new_matching(before, pattern, wait_s):
    rx = re.compile(pattern, re.I)
    end = time.time() + wait_s
    while True:
        now = window_snapshot()
        fresh = {h: d for h, d in now.items() if h not in before}
        # A browser that was already open reuses its window: title change counts as new.
        changed = {h: d for h, d in now.items() if h in before and before[h] != d
                   and re.search(r"\| (msedge|chrome|firefox|brave)\.exe$", d, re.I)}
        hits = {h: d for h, d in {**fresh, **changed}.items() if rx.search(d)}
        if hits or time.time() >= end:
            return hits, fresh
        time.sleep(0.15)


def focus_scenario(rpc, args):
    """'switch to X' must find a minimized window and put it in front."""
    prompt = "switch to calculator (minimized)"
    before = window_snapshot()
    rpc.send({"cmd": "send", "text": "open calculator"})
    rpc.wait_ev({"done", "error"}, args.timeout)
    hits, _ = new_matching(before, r"calculator", args.settle)
    res = {"prompt": prompt, "ok": False, "tier": "", "ms": 0, "said": "", "err": "",
           "why": "calculator did not open", "front": "", "opened": []}
    if hits:
        hwnd = next(iter(hits))
        time.sleep(1.0)
        user32.ShowWindow(hwnd, 6)  # SW_MINIMIZE
        time.sleep(0.6)
        t0 = time.time()
        rpc.send({"cmd": "send", "text": "switch to calculator"})
        evs = rpc.wait_ev({"done", "error"}, args.timeout)
        res["ms"] = int((time.time() - t0) * 1000)
        res["tier"], res["said"], res["err"] = summarize(evs)
        time.sleep(0.5)
        up = not user32.IsIconic(hwnd) and user32.GetForegroundWindow() == hwnd
        res["ok"] = up
        res["why"] = "" if up else "window stayed minimized or behind"
        res["front"] = "front" if up else "behind"
        user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
    mark = "PASS" if res["ok"] else "FAIL"
    print(f"{mark}  {prompt!r:40} tier={res['tier'] or '-':12} {res['ms']:6}ms  {res['front']:6} "
          f"{res['why'] or res['said'] or res['err']}", flush=True)
    return res


def summarize(evs):
    tier, text, err = "", "", ""
    for ev in evs:
        k = ev.get("ev")
        if k == "action":
            tier, text = ev.get("tier", ""), ev.get("text", "")
        elif k == "reply":
            tier, text = ev.get("tier", ""), ev.get("text", "")
        elif k in ("error", "blocked"):
            err = ev.get("text", "")
        elif k == "confirm_dialog":
            err = err or "confirm dialog shown"
        elif k == "timeout":
            err = err or "timeout"
    return tier, text, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=DEFAULT_EXE)
    ap.add_argument("--only", default="")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--timeout", type=float, default=45)
    ap.add_argument("--settle", type=float, default=6.0, help="seconds to wait for a window")
    ap.add_argument("--max-steps", default="4")
    ap.add_argument("--json", default="")
    ap.add_argument("--prompt", action="append", default=[],
                    help="extra case 'prompt=>regex' (empty regex = must not claim success)")
    args = ap.parse_args()

    cases = list(CASES)
    if args.prompt:
        cases = []
        for p in args.prompt:
            prompt, _, rx = p.partition("=>")
            cases.append((prompt.strip(), rx.strip() or None))
    if args.only:
        cases = [c for c in cases if args.only.lower() in c[0].lower()]

    if not hold_desktop_awake():
        print("screen saver / lock screen is up and could not be closed: nothing can be tested")
        return 2
    guard = notepad_guard.Guard()

    extra = ["--max-steps", args.max_steps]
    rpc = None
    if not args.once:
        rpc = Rpc(args.exe, extra)
        ready = rpc.wait_ev({"ready"}, 60)
        if ready[-1].get("ev") != "ready":
            print("RPC never became ready:", ready, "\n".join(rpc.err[-10:]))
            return 2
        print("ready:", json.dumps(ready[-1]))

    results = []
    for prompt, expect in cases:
        before = window_snapshot()
        pids_before = window_pids(before)
        t0 = time.time()
        if rpc:
            rpc.send({"cmd": "send", "text": prompt})
            evs = rpc.wait_ev({"done", "error"}, args.timeout)
            if evs[-1].get("ev") in ("timeout", "eof"):
                # A hung turn poisons every later case: restart the process.
                rpc.p.kill()
                rpc = Rpc(args.exe, extra)
                rpc.wait_ev({"ready"}, 60)
        else:
            evs = run_once(args.exe, prompt, [], args.timeout)
        took_ms = int((time.time() - t0) * 1000)
        tier, text, err = summarize(evs)
        claimed = bool(tier) and not err and tier not in ("chat", "vision-chat")

        if expect:
            hits, fresh = new_matching(before, expect, args.settle)
            note = ""
            if not hits and claimed:
                # Single-instance app that was already running: its old window must come up.
                rx = re.compile(expect, re.I)
                hits = {h: d for h, d in window_snapshot().items() if h in before and rx.search(d)}
                note = "already open, " if hits else ""
            ok = bool(hits)
            front = "behind"
            end = time.time() + 3.0
            while ok and time.time() < end:  # the raise is asynchronous
                if user32.GetForegroundWindow() in hits:
                    front = "front"
                    break
                time.sleep(0.1)
            if note:
                fresh = {}
                front = note + front
            why = "" if ok else ("no window appeared" if claimed else f"not opened: {err or text or 'no action'}")
        else:
            time.sleep(1.5)
            hits, fresh = {}, {h: d for h, d in window_snapshot().items() if h not in before}
            ok = not claimed
            front = ""
            why = "" if ok else "claimed success for something that cannot open"

        # Close only new windows that match what this case asked for (never a pre-existing
        # window, never an unrelated one that happened to appear meanwhile).
        for h, d in fresh.items():
            if d.startswith(CONFIRM_TITLE):
                user32.PostMessageW(h, WM_COMMAND, IDNO, 0)
            elif h in hits:
                guard.close_scratch(h)
        time.sleep(0.4)
        # Elevated / UIAccess windows (Task Manager, On-Screen Keyboard) ignore WM_CLOSE from a
        # normal process: end the process instead, but only one this case started.
        for h in hits:
            if h in fresh and user32.IsWindow(h) and not notepad_guard.is_notepad(h):
                pid = wt.DWORD(0)
                user32.GetWindowThreadProcessId(h, ctypes.byref(pid))
                if pid.value and pid.value not in pids_before:
                    time.sleep(0.6)
                    if user32.IsWindow(h):
                        subprocess.run(["taskkill", "/F", "/PID", str(pid.value)],
                                       capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)

        results.append({
            "prompt": prompt, "ok": ok, "tier": tier, "ms": took_ms, "said": text,
            "err": err, "why": why, "front": front, "opened": sorted(set(fresh.values()))[:4],
        })
        mark = "PASS" if ok else "FAIL"
        print(f"{mark}  {prompt!r:40} tier={tier or '-':12} {took_ms:6}ms  {front:6} {why or text or err}", flush=True)
        if guard.check():
            break

    if rpc and not args.only and not args.prompt:
        results.append(focus_scenario(rpc, args))
    if rpc:
        rpc.close()
    touched = guard.finish()
    passed = sum(r["ok"] for r in results)
    behind = [r["prompt"] for r in results if r.get("front", "").endswith("behind")]
    if behind:
        print(f"opened behind other windows ({len(behind)}): " + ", ".join(behind))
    print(f"\n{passed}/{len(results)} passed")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
    if touched:
        return 3
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

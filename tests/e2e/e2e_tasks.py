"""End-to-end test of what happens after something is open: typing, window hotkeys,
searches, chat, screen questions and one model-driven multi-step task.

    python tests/e2e/e2e_tasks.py              # all scenarios, debug binary
    python tests/e2e/e2e_tasks.py --only type  # scenarios whose name contains a word
    python tests/e2e/e2e_tasks.py --only type --repeat 10
    python tests/e2e/e2e_tasks.py --model      # plus the vision-model scenario (see below)

Every scenario works in a Notepad or browser window it opened itself and closes it again.
Notepad windows that were open before, or that Notepad restores from the last session, are
fenced off by notepad_guard: the run stops if one of them changes.
"""

import argparse
import re
import sys
import time

import e2e_open as h
import notepad_guard

user32 = h.user32
child_text = notepad_guard.child_text
GUARD = None


def send(rpc, text, timeout=60):
    rpc.send({"cmd": "send", "text": text})
    evs = rpc.wait_ev({"done", "error"}, timeout)
    tier, said, err = h.summarize(evs)
    return tier, said, err, evs


def in_front(hwnd, seconds=3.0):
    end = time.time() + seconds
    while time.time() < end:
        if user32.GetForegroundWindow() == hwnd:
            return True
        time.sleep(0.1)
    return False


def open_notepad(rpc):
    """(hwnd, '') for a new, empty, single-tab Notepad window in front, else (None, why)."""
    before = h.window_snapshot()
    send(rpc, "open notepad")
    hits, _ = h.new_matching(before, r"notepad", 8)
    hits = [hw for hw in hits if notepad_guard.is_notepad(hw)]
    if not hits:
        return None, "notepad did not open"
    hwnd = hits[0]
    time.sleep(0.5)
    why = GUARD.scratch_problem(hwnd)
    if not why and not in_front(hwnd):
        why = "new notepad window is not in front"
    if why:
        close(hwnd)
        return None, why
    return hwnd, ""


def new_notepad(before, seconds):
    hits, _ = h.new_matching(before, r"notepad", seconds)
    for hw in hits:
        if notepad_guard.is_notepad(hw) and not GUARD.owns(hw):
            return hw
    return None


def close(hwnd):
    if notepad_guard.is_notepad(hwnd):
        GUARD.close_scratch(hwnd)
    else:
        user32.PostMessageW(hwnd, h.WM_CLOSE, 0, 0)
        time.sleep(0.5)


def s_type(rpc):
    """'type ...' lands in the window that was just opened."""
    hwnd, why = open_notepad(rpc)
    if not hwnd:
        return False, why
    tier, said, err, _ = send(rpc, "type Hello from Clippy 123")
    time.sleep(0.6)
    text = child_text(hwnd)
    cleared = False
    if in_front(hwnd, 0.5):
        send(rpc, "select all")
        send(rpc, "press delete")
        time.sleep(0.3)
        cleared = child_text(hwnd).strip() == ""
    close(hwnd)
    if "Hello from Clippy 123" not in text:
        return False, f"typed text missing (tier={tier} err={err} got={text[:60]!r})"
    return cleared, "typed, then select all + delete cleared it" if cleared else "select all / delete did not clear"


def s_window_keys(rpc):
    """'maximize' and 'close window' act on the foreground window."""
    hwnd, why = open_notepad(rpc)
    if not hwnd:
        return False, why
    send(rpc, "maximize")
    time.sleep(0.7)
    zoomed = bool(user32.IsZoomed(hwnd))
    if not in_front(hwnd, 0.5):
        close(hwnd)
        return False, "notepad lost the foreground, not sending close window"
    send(rpc, "close window")
    time.sleep(1.0)
    gone = not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd)
    if not gone:
        close(hwnd)
    return zoomed and gone, f"maximized={zoomed} closed={gone}"


def s_search(rpc):
    """'search youtube for ...' opens the results page in the browser."""
    before = h.window_snapshot()
    tier, said, err, _ = send(rpc, "search youtube for clippy clappy e2e")
    hits, fresh = h.new_matching(before, r"clippy clappy e2e|youtube", 10)
    for hw in hits:
        if hw in fresh:
            close(hw)
    return bool(hits), said or err or "no browser window showed the search"


def s_chat(rpc):
    """A plain question gets a text answer and touches nothing."""
    before = h.window_snapshot()
    tier, said, err, _ = send(rpc, "what is 12 plus 30?", 90)
    opened = [d for hw, d in h.window_snapshot().items() if hw not in before]
    ok = tier == "chat" and "42" in said and not opened
    return ok, f"tier={tier} said={said[:80]!r} {err}"


def s_screen_question(rpc):
    """A question about the screen is answered from one frame, without clicking."""
    hwnd, why = open_notepad(rpc)
    if not hwnd:
        return False, why
    send(rpc, "type The secret word is PINEAPPLE")
    time.sleep(0.5)
    tier, said, err, _ = send(rpc, "what does this say on my screen?", 120)
    close(hwnd)
    ok = tier == "vision-chat" and "pineapple" in said.lower()
    return ok, f"tier={tier} said={said[:90]!r} {err}"


def s_multistep(rpc):
    """'open notepad and type ...' is settled locally: opens, waits for the window, types."""
    before = h.window_snapshot()
    t0 = time.time()
    tier, said, err, evs = send(rpc, "open notepad and type hello world", 180)
    took = time.time() - t0
    hwnd = new_notepad(before, 6)
    if not hwnd:
        return False, f"notepad did not open ({err})"
    time.sleep(0.5)
    text = child_text(hwnd)
    close(hwnd)
    ok = text.strip().lower() == "hello world" and tier == "reflex"
    return ok, f"{took:.1f}s tier={tier} text={text[:40]!r} {err}"


def s_model_types_once(rpc):
    """A task only the vision model can do ends after one go: text is not typed again and again."""
    hwnd, why = open_notepad(rpc)
    if not hwnd:
        return False, why
    time.sleep(0.5)
    t0 = time.time()
    tier, said, err, evs = send(rpc, "in this notepad window enter the words hello world", 240)
    took = time.time() - t0
    time.sleep(0.5)
    text = child_text(hwnd)
    close(hwnd)
    n = text.lower().count("hello world")
    return n == 1 and not err, f"{took:.1f}s tier={tier} typed {n}x text={text[:50]!r} {err}"


def s_no_typing_into_menu(rpc):
    """Text is not typed while a menu is open: its letters would run menu shortcuts."""
    hwnd, why = open_notepad(rpc)
    if not hwnd:
        return False, why
    send(rpc, "press alt+e")  # Notepad's Edit menu
    time.sleep(0.6)
    if not notepad_guard.focus_is_menu():
        close(hwnd)
        return False, "the Edit menu did not open"
    # "zz": no Notepad menu has a z shortcut, so a miss here types nothing harmful.
    tier, said, err, _ = send(rpc, "type zz")
    time.sleep(0.4)
    text = child_text(hwnd)
    for _ in range(3):
        if not notepad_guard.focus_is_menu():
            break
        send(rpc, "press escape")
        time.sleep(0.5)
    close(hwnd)
    return "menu" in err and text == "", f"err={err[:70]!r} text={text!r}"


def s_not_installed_multistep(rpc):
    """'open chrome and ...' without Chrome says so instead of hunting for it."""
    t0 = time.time()
    tier, said, err, _ = send(rpc, "open chrome and search for cats", 60)
    took = time.time() - t0
    return "not installed" in err and took < 5, f"{took:.1f}s {err or said}"


def saver_running():
    import ctypes
    on = ctypes.c_int(0)
    user32.SystemParametersInfoW(0x0072, 0, ctypes.byref(on), 0)  # SPI_GETSCREENSAVERRUNNING
    return bool(on.value)


def s_screen_saver(rpc):
    """A command sent while the screen saver runs closes the saver and is carried out."""
    user32.PostMessageW(user32.GetDesktopWindow(), 0x0112, 0xF140, 0)  # WM_SYSCOMMAND, SC_SCREENSAVE
    end = time.time() + 6
    while time.time() < end and not saver_running():
        time.sleep(0.1)
    if not saver_running():
        return True, "skipped: no screen saver started on this PC"
    time.sleep(1.0)
    before = h.window_snapshot()
    t0 = time.time()
    tier, said, err, _ = send(rpc, "open calculator")
    hits, fresh = h.new_matching(before, r"calculator", 8)
    took = time.time() - t0
    still = saver_running()
    for hw in hits:
        if hw in fresh:
            close(hw)
    h.hold_desktop_awake()
    ok = bool(hits) and not still
    return ok, f"{took:.1f}s {said or err or 'no calculator window'}" + (" (saver still running)" if still else "")


def s_find_file(rpc):
    """'find the doc that has X in it' names the file and shows it in its folder."""
    import os
    docs = os.path.join(os.environ["USERPROFILE"], "Documents")
    name = "clippy e2e search note.txt"
    path = os.path.join(docs, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write("Clippy test note. The secret phrase is zebraquartz lighthouse seven.\n")
    try:
        said, took = "", 0.0
        end = time.time() + 30  # Windows Search indexes a new file within a few seconds
        while time.time() < end:
            before = h.window_snapshot()
            t0 = time.time()
            tier, said, err, _ = send(rpc, "find the doc that has zebraquartz in it")
            took = time.time() - t0
            if name in (said or ""):
                break
            time.sleep(2)
        hits, fresh = h.new_matching(before, r"Documents", 6)
        for hw in hits:
            if hw in fresh:
                close(hw)
        tier2, said2, err2, _ = send(rpc, "find the doc that has qqzzxxnothing in it")
        ok = name in (said or "") and tier == "files" and bool(hits) and "No file" in (said2 or "")
        return ok, f"{took:.2f}s tier={tier} folder shown={bool(hits)} said={(said or err)[:50]!r} / {(said2 or err2)[:30]!r}"
    finally:
        os.remove(path)


SCENARIOS = [
    ("works with the screen saver on", s_screen_saver),
    ("find a file by what is in it", s_find_file),
    ("type into the opened window", s_type),
    ("window keys (maximize, close window)", s_window_keys),
    ("search youtube", s_search),
    ("chat question", s_chat),
    ("screen question", s_screen_question),
    ("multi-step: open notepad and type", s_multistep),
    ("no typing into an open menu", s_no_typing_into_menu),
    ("multi-step with a missing app", s_not_installed_multistep),
]

# Only with --model. The vision model picks its own clicks, so this one is not repeatable and
# it clicks where it likes: it has opened Notepad's Edit menu and a recent file. Run it with
# nothing unsaved on screen.
MODEL_SCENARIOS = [
    ("model task types once", s_model_types_once),
]


def main():
    global GUARD
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=h.DEFAULT_EXE)
    ap.add_argument("--only", default="")
    ap.add_argument("--repeat", type=int, default=1, help="run each scenario N times (flake hunt)")
    ap.add_argument("--model", action="store_true", help="also run the vision-model scenario")
    args = ap.parse_args()
    scenarios = SCENARIOS + (MODEL_SCENARIOS if args.model else [])
    if not h.hold_desktop_awake():
        print("screen saver / lock screen is up and could not be closed: nothing can be tested")
        return 2
    GUARD = notepad_guard.Guard()
    rpc = h.Rpc(args.exe, ["--max-steps", "8"])
    ready = rpc.wait_ev({"ready"}, 60)
    if ready[-1].get("ev") != "ready":
        print("RPC never became ready:", ready)
        GUARD.finish()
        return 2
    passed = total = 0
    touched = ""
    for name, fn in [s for s in scenarios for _ in range(max(1, args.repeat))]:
        if args.only and args.only.lower() not in name.lower():
            continue
        total += 1
        try:
            ok, note = fn(rpc)
        except Exception as e:  # a broken scenario must not hide the others
            ok, note = False, f"scenario crashed: {e!r}"
        passed += bool(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name:40} {re.sub(r'\\s+', ' ', str(note))}", flush=True)
        touched = GUARD.check()
        if touched:
            break
    rpc.close()
    touched = GUARD.finish() or touched
    print(f"\n{passed}/{total} passed")
    if touched:
        return 3
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())

"""Everyday commands, as people say them, through the real program: heard, understood, settled.

    python tests/e2e/e2e_everyday.py            # understood: the sentences as text (dry run)
    python tests/e2e/e2e_everyday.py --spoken   # heard: Windows' voices say them, ears.py reads them
    python tests/e2e/e2e_everyday.py --model    # understood, with the sentences that need the model

Nothing is clicked, typed, opened or played aloud: the program runs with --dry-run and the
voices speak into files. A sentence passes on what came of it, not on the program saying it is
done: "Open Netflix", "done", with nothing opened is a failure. Add what went wrong for real
(%LOCALAPPDATA%\\ClippyClappy\\history.jsonl) here.

--spoken needs a Python with faster-whisper and sounddevice, and the speech model (README).
"""

import argparse
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HIDDEN = 0x08000000  # CREATE_NO_WINDOW

# (said, what has to come of it: a pattern for "<tier>: <text>")
NO_MODEL = [
    ("open youtube", r"reflex: Opened YouTube"),
    ("open youtube and search for lofi music", r"reflex: Searched YouTube"),
    ("play some jazz on youtube", r"reflex: Searched YouTube"),
    ("I want to watch netflix", r"reflex: Opened Netflix"),
    ("look up flights to seattle", r"reflex: Searched Google"),
    ("google the weather in anchorage", r"reflex: Searched Google"),
    ("what's the weather", r"reflex: Searched Google"),
    ("pull up my email", r"reflex: Opened (Gmail|Outlook|Mail)"),
    ("minimize everything", r"reflex: Minimized all"),
    ("show me my desktop", r"reflex: Toggled desktop"),
    ("turn the volume down", r"reflex: Volume down"),
    ("turn it up a bit", r"reflex: Volume up"),
    ("make it louder", r"reflex: Volume up"),
    ("mute", r"reflex: Toggled mute"),
    ("pause the music", r"reflex: Toggled playback"),
    ("skip this song", r"reflex: Next track"),
    ("bring up settings", r"reflex: Opened Settings"),
    ("open my downloads", r"reflex: Opened Downloads"),
    ("lock my computer", r"reflex: Locked"),
    ("what time is it", r"clock: \d+:\d\d [AP]M"),
    ("what day is it", r"clock: \w+day, \w+ \d+"),
    ("turn on dark mode", r"(reflex: Dark mode|window: .*dark)"),
    ("turn the brightness down", r"reflex: Opened Display"),
    ("start a new note", r"reflex: Opened Notepad"),
    ("open notepad", r"reflex: Opened Notepad"),
    ("open calculator", r"reflex: Opened Calculator"),
    ("open edge", r"reflex: Opened .*Edge"),
    ("find the pdf about the lease", r"(files: |blocked: (Nothing|No|Windows Search is turned off))"),
]
# Settled with the model; a plain "can't" is a pass, a claim is not.
WITH_MODEL = [
    ("turn on bluetooth", r"(plan: .*luetooth|blocked: )"),
    ("make me a sandwich", r"(blocked: |chat: )"),
    ("reply to mom and say I am on my way", r"(plan: |blocked: )"),
    ("open the last thing I downloaded", r"(blocked: |files: )"),
    ("thanks that was great", r"chat: "),
    ("what's the capital of alaska", r"chat: .*Juneau"),
]


def run_understood(exe, cases, seconds):
    p = subprocess.Popen(
        [exe, "--rpc", "--dry-run", "--local-only", "--no-overlay", "--no-composer", "--no-playbooks"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", creationflags=HIDDEN)
    lines = queue.Queue()
    threading.Thread(target=lambda: [lines.put(json.loads(x)) for x in p.stdout], daemon=True).start()

    def send(**cmd):
        p.stdin.write(json.dumps(cmd) + "\n")
        p.stdin.flush()

    def until(kinds, limit):
        got, end = [], time.time() + limit
        while time.time() < end:
            try:
                got.append(lines.get(timeout=max(0.01, end - time.time())))
            except queue.Empty:
                break
            if got[-1]["ev"] in kinds:
                return got
        return got + [{"ev": "blocked", "text": f"TIMEOUT after {limit} s"}]

    until({"ready"}, 20)
    failed = 0
    try:
        for said, want in cases:
            for _ in range(3):
                t = time.time()
                send(cmd="send", text=said)
                got = until({"done", "error"}, seconds)
                # somebody using the mouse is no fault of the sentence
                if not any("paused" in str(e.get("text", "")) for e in got):
                    break
            if "TIMEOUT" in str(got[-1]):
                send(cmd="stop")
                until({"done", "error"}, 10)
            came = [f"{e.get('tier', e['ev'])}: {e.get('text', '')}" for e in got if e["ev"] in ("action", "reply", "blocked", "error")]
            ok = any(re.search(want, c, re.I) for c in came)
            failed += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {time.time() - t:5.1f} s  {said:42} {came[0][:90] if came else '-'}", flush=True)
        send(cmd="quit")
        p.wait(5)
    finally:
        p.kill()
    return failed


SPEAK = r"""
param($Dir)
Add-Type -AssemblyName System.Speech
$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, 'Sixteen', 'Mono')
$t = New-Object System.Speech.Synthesis.SpeechSynthesizer
$said = Get-Content (Join-Path $Dir 'said.txt') -Encoding UTF8
$v = 0
foreach ($voice in $t.GetInstalledVoices()) {
  $t.SelectVoice($voice.VoiceInfo.Name); $i = 0
  foreach ($s in $said) { $t.SetOutputToWaveFile((Join-Path $Dir "$v-$i.wav"), $f); $t.Speak($s); $i++ }
  $v++
}
$t.SetOutputToNull()
"""


def find_ears():
    local = os.environ["LOCALAPPDATA"]
    models = os.path.join(local, "ClippyClappy", "models")
    listed = []
    if os.path.isfile(os.path.join(models, "elsewhere.txt")):
        listed = [x.strip().strip('"') for x in open(os.path.join(models, "elsewhere.txt"), encoding="utf-8")]
    names = ["faster-whisper-small.en", "faster-whisper-base.en"]
    folders = [f for n in names for f in [os.path.join(models, n)] + [x for x in listed if x.replace("/", "\\").endswith(n)]]
    model = next((f for f in folders if os.path.isfile(os.path.join(f, "model.bin"))), None)
    root = os.path.join(local, "Programs", "Python")
    homes = [os.path.dirname(sys.executable)] + [os.path.join(root, d) for d in (os.listdir(root) if os.path.isdir(root) else [])]
    python = next((os.path.join(h, "python.exe") for h in homes if os.path.isdir(os.path.join(h, "Lib", "site-packages", "faster_whisper"))), None)
    return python, model


def words(text):
    text = text.lower().replace("you tube", "youtube").replace("note pad", "notepad").replace("e-mail", "email")
    return re.sub(r"[^a-z0-9]+", " ", text.replace("'", "")).split()


def run_spoken(cases, seconds):
    python, model = find_ears()
    if not python or not model:
        sys.exit("no Python with faster-whisper, or no speech model")
    with tempfile.TemporaryDirectory() as d:
        said = [("Hey Clippy, " if i % 2 else "Clippy, ") + s for i, (s, _) in enumerate(cases)]
        with open(os.path.join(d, "said.txt"), "w", encoding="utf-8-sig") as f:
            f.write("\n".join(said))
        with open(os.path.join(d, "speak.ps1"), "w") as f:
            f.write(SPEAK)
        subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", os.path.join(d, "speak.ps1"), "-Dir", d],
                       check=True, creationflags=HIDDEN)
        wavs = sorted((x for x in os.listdir(d) if x.endswith(".wav")), key=lambda x: [int(n) for n in x[:-4].split("-")][::-1])
        p = subprocess.Popen([python, "-I", "-u", os.path.join(REPO, "src", "ears.py"), model] + [os.path.join(d, w) for w in wavs],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=HIDDEN)
        right, times, end = 0, [], time.time() + seconds
        for line in p.stdout:
            got = json.loads(line)
            if "error" in got:
                sys.exit(got["error"])
            want = said[int(os.path.basename(got["file"])[:-4].split("-")[1])]
            ok = words(got["heard"]) == words(want)
            right += ok
            times.append(got["ms"])
            if not ok:
                print(f"MISS  {want!r} was heard as {got['heard']!r}", flush=True)
            if time.time() > end:
                print("out of time")
                break
        p.kill()
        p.wait()
        times.sort()
        print(f"heard {right} of {len(times)} right, {times[len(times) // 2]} ms each (median)")
        return 0 if right >= 0.9 * len(times) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join(REPO, "target", "debug", "clippy-clappy.exe"))
    ap.add_argument("--spoken", action="store_true")
    ap.add_argument("--model", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.spoken:
        sys.exit(run_spoken(NO_MODEL, 75))
    cases = [c for c in NO_MODEL + (WITH_MODEL if a.model else []) if a.only in c[0]]
    failed = run_understood(a.exe, cases, 25 if a.model else 6)
    print(f"{len(cases) - failed} of {len(cases)} understood")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

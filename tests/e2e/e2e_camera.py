"""End-to-end test of the camera view: a name over the head, rock paper scissors, a question
about what the camera shows.

    python tests/e2e/e2e_camera.py                 # stand-in pictures, debug binary
    python tests/e2e/e2e_camera.py --exe <path>
    python tests/e2e/e2e_camera.py --real          # 6 s of the real webcam: numbers only
    python tests/e2e/e2e_camera.py --hands 120     # hand reading scored on 120 hard frames

The binary reads a picture in place of the webcam (CLIPPY_CAMERA_FILE), so the test knows
what is in front of the "camera": a portrait with a rock, paper or scissors hand next to it,
or with no hand. The pictures are built on first run from four public photos on Wikimedia
Commons (NASA portrait of Sally Ride, public domain; the three hand photos by Sertion,
CC BY-SA 3.0) and kept in %TEMP%\\clippy-e2e-camera. Nothing from the real webcam is saved
or shown by --real: it prints size, frame rate, brightness and how often a face was found.
"""

import argparse
import ctypes
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request

import e2e_open as h

user32 = h.user32
CACHE = os.path.join(tempfile.gettempdir(), "clippy-e2e-camera")
SOURCES = {
    "face.jpg": "Sally_Ride_(1984).jpg",
    "rock.png": "Rock-paper-scissors_(rock).png",
    "paper.png": "Rock-paper-scissors_(paper).png",
    "scissors.png": "Rock-paper-scissors_(scissors).png",
}


def pictures():
    """Paths of the four stand-in frames, built once."""
    from PIL import Image, ImageFilter
    os.makedirs(CACHE, exist_ok=True)
    for name, title in SOURCES.items():
        path = os.path.join(CACHE, name)
        if not os.path.exists(path):
            url = "https://commons.wikimedia.org/wiki/Special:FilePath/" + urllib.parse.quote(title) + "?width=640"
            req = urllib.request.Request(url, headers={"User-Agent": "e2e-camera-test/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as f:
                f.write(r.read())
    out = {}
    face = Image.open(os.path.join(CACHE, "face.jpg")).convert("RGB")
    for kind in ("rock", "paper", "scissors", "nohand"):
        path = os.path.join(CACHE, f"frame_{kind}.png")
        out[kind] = path
        if os.path.exists(path):
            continue
        w, hgt = 1280, 720
        bg = Image.new("RGB", (w, hgt))
        px = bg.load()
        for y in range(hgt):
            for x in range(w):
                px[x, y] = (88 + (x * 30) // w, 84 + (y * 26) // hgt, 78 + ((x + y) * 18) // (w + hgt))
        bg = bg.filter(ImageFilter.GaussianBlur(3))
        fh = 560
        bg.paste(face.resize((int(face.width * fh / face.height), fh)), (260, hgt - fh))
        if kind != "nohand":
            hand = Image.open(os.path.join(CACHE, f"{kind}.png")).convert("RGBA").resize((300, 300))
            bg.paste(hand, (800, 250), hand)
        bg.save(path)
    return out


HANDS_URL = "https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip"


def hand_set():
    """Folder of 372 rendered hands (many people, poses, angles): a 29 MB download, once."""
    import zipfile
    folder = os.path.join(CACHE, "hands")
    if os.path.isdir(folder) and len(os.listdir(folder)) >= 300:
        return folder
    os.makedirs(folder, exist_ok=True)
    archive = os.path.join(CACHE, "rps-test-set.zip")
    if not os.path.exists(archive):
        print("downloading the hand pictures (29 MB) ...", flush=True)
        urllib.request.urlretrieve(HANDS_URL, archive)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            parts = name.split("/")
            if name.lower().endswith(".png") and len(parts) >= 2 and parts[-2] in ("rock", "paper", "scissors"):
                with open(os.path.join(folder, parts[-2] + "_" + os.path.basename(name)), "wb") as f:
                    f.write(z.read(name))
    return folder


def hard_frames(count, folder):
    """Write `count` webcam-like frames into `folder`: a hand from the set beside, in front of
    or above a person, at five sizes, twelve tilts, three light levels (down to a dim room)
    and three amounts of blur; every twelfth frame has no hand. Returns {file: settings}."""
    import random
    from PIL import Image, ImageChops, ImageEnhance, ImageFilter
    hands = hand_set()
    pictures()
    face = Image.open(os.path.join(CACHE, "face.jpg")).convert("RGB")
    rng = random.Random(20261219)
    files = sorted(os.listdir(hands))
    specs = []
    while len(specs) < count:
        i = len(specs)
        if i % 12 == 11:
            specs.append({"kind": "none", "seed": rng.randint(0, 10**9), "light": rng.choice([1.0, 0.35]), "blur": 0})
            continue
        f = rng.choice(files)
        specs.append({"kind": f.split("_")[0], "file": f, "seed": rng.randint(0, 10**9),
                      "size": rng.choice([120, 160, 220, 300, 380]),
                      "angle": rng.choice([0, 0, 20, -20, 45, -45, 70, -70, 90, -90, 135, 180]),
                      "mirror": rng.random() < 0.5, "place": rng.choice(["side", "side", "front", "head"]),
                      "light": rng.choice([1.0, 1.0, 0.6, 0.35]), "blur": rng.choice([0, 0, 0, 1.5, 3])})
    out = {}
    for i, spec in enumerate(specs):
        r = random.Random(spec["seed"])
        w, hgt = 1280, 720
        bg = Image.new("RGB", (w, hgt))
        r0, g0, b0 = r.choice([(88, 84, 78), (120, 118, 110), (60, 70, 82), (150, 140, 128)])
        px = bg.load()
        for y in range(hgt):
            for x in range(w):
                px[x, y] = (r0 + (x * 30) // w, g0 + (y * 26) // hgt, b0 + ((x + y) * 18) // (w + hgt))
        bg = bg.filter(ImageFilter.GaussianBlur(3))
        fh = r.choice([420, 520, 600])
        person = face.resize((int(face.width * fh / face.height), fh))
        fx = r.choice([120, 300, 480])
        bg.paste(person, (fx, hgt - fh))
        if spec["kind"] != "none":
            im = Image.open(os.path.join(hands, spec["file"])).convert("RGB")
            dark = ImageChops.invert(im.convert("L")).point(lambda v: 255 if v > 28 else 0)
            vivid = im.convert("HSV").split()[1].point(lambda v: 255 if v > 40 else 0)
            mask = ImageChops.lighter(dark, vivid).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(1.2))
            hand = im.convert("RGBA")
            hand.putalpha(mask)
            hand = hand.resize((spec["size"], spec["size"]))
            if spec["mirror"]:
                hand = hand.transpose(Image.FLIP_LEFT_RIGHT)
            hand = hand.rotate(spec["angle"], expand=True, resample=Image.BICUBIC)
            if spec["place"] == "side":
                x = r.randint(fx + person.width - 40, max(fx + person.width - 39, w - hand.width - 10))
                y = r.randint(60, max(61, hgt - hand.height - 20))
            elif spec["place"] == "front":
                x = r.randint(fx, max(fx + 1, fx + person.width - hand.width // 2))
                y = r.randint(hgt // 2, max(hgt // 2 + 1, hgt - hand.height))
            else:
                x = r.randint(max(0, fx - hand.width), max(1, fx))
                y = r.randint(20, 200)
            bg.paste(hand, (x, y), hand)
        if spec["light"] != 1.0:
            bg = ImageEnhance.Brightness(bg).enhance(spec["light"])
            bg = Image.blend(bg, Image.effect_noise(bg.size, 14).convert("RGB"), 0.10)
        if spec["blur"]:
            bg = bg.filter(ImageFilter.GaussianBlur(spec["blur"]))
        name = f"{i:04d}_{spec['kind']}.png"
        bg.save(os.path.join(folder, name))
        out[name] = spec
    return out


def hands_test(exe, count):
    """Score the binary's hand reading (`--read-hands`) on `count` hard frames."""
    import shutil
    from collections import defaultdict
    folder = os.path.join(CACHE, "hard")
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    specs = hard_frames(count, folder)
    p = subprocess.run([exe, "--read-hands", folder], capture_output=True, text=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    rows = []
    for line in p.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[0] in specs:
            rows.append({**specs[parts[0]], "got": parts[1], "ms": int(parts[2])})
    if not rows:
        print("nothing was read:", (p.stdout + p.stderr)[-300:])
        return 1

    def table(title, key, keep=lambda r: True):
        d = defaultdict(lambda: [0, 0])
        for r in rows:
            if keep(r):
                d[key(r)][0] += r["got"] == r["kind"]
                d[key(r)][1] += 1
        print(f"{title:7}", "  ".join(f"{k}: {a}/{b}" for k, (a, b) in sorted(d.items(), key=lambda kv: str(kv[0]))))

    hand = lambda r: r["kind"] != "none"
    table("sign", lambda r: r["kind"])
    table("size", lambda r: r["size"], hand)
    table("tilt", lambda r: abs(r["angle"]), hand)
    table("light", lambda r: r["light"])
    table("blur", lambda r: r["blur"], hand)
    table("place", lambda r: r["place"], hand)
    right = sum(r["got"] == r["kind"] for r in rows)
    times = sorted(r["ms"] for r in rows)
    print(f"\n{right}/{len(rows)} right ({100 * right // len(rows)}%), a read takes {times[len(times) // 2] / 1000:.1f} s (median)")
    return 0


def camera_window():
    user32.FindWindowW.restype = ctypes.c_void_p
    return user32.FindWindowW("ClippyClappyCamera", None)


def send(rpc, text, timeout=90):
    rpc.send({"cmd": "send", "text": text})
    evs = rpc.wait_ev({"done", "error"}, timeout)
    tier, said, err = h.summarize(evs)
    return tier, said or "", err or ""


def with_picture(exe, picture, steps):
    """Run prompts in one binary that sees `picture`; returns [(prompt, tier, said, err, s)]."""
    os.environ["CLIPPY_CAMERA_FILE"] = picture
    rpc = h.Rpc(exe, [])
    out = []
    try:
        if rpc.wait_ev({"ready"}, 60)[-1].get("ev") != "ready":
            return [("start", "", "", "RPC never became ready", 0.0)]
        for prompt in steps:
            t0 = time.time()
            tier, said, err = send(rpc, prompt)
            out.append((prompt, tier, said, err, time.time() - t0))
    finally:
        rpc.close()
        os.environ.pop("CLIPPY_CAMERA_FILE", None)
        end = time.time() + 5
        while camera_window() and time.time() < end:
            time.sleep(0.1)
    return out


def real_camera(exe):
    p = subprocess.Popen([exe, "--once", "show me the camera", "--no-overlay", "--no-composer"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         creationflags=subprocess.CREATE_NO_WINDOW)
    end = time.time() + 30
    while time.time() < end and not camera_window():
        time.sleep(0.1)
    hwnd = camera_window()
    if hwnd:
        time.sleep(6)
        user32.PostMessageW(ctypes.c_void_p(hwnd), h.WM_CLOSE, 0, 0)
    try:
        text, _ = p.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        p.kill()
        text, _ = p.communicate()
    lines = [line for line in text.splitlines() if line.startswith("[camera")]
    print("\n".join(lines) or text[-400:])
    return 0 if hwnd and any("frames a second" in line for line in lines) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=h.DEFAULT_EXE)
    ap.add_argument("--real", action="store_true", help="open the real webcam for 6 s and print its numbers")
    ap.add_argument("--hands", type=int, default=0, metavar="N",
                    help="score the hand reading on N hard frames (many hands, sizes, tilts, light)")
    args = ap.parse_args()
    exe = os.path.abspath(args.exe)
    if args.hands:
        return hands_test(exe, args.hands)
    if not h.hold_desktop_awake():
        print("screen saver / lock screen is up and could not be closed: nothing can be tested")
        return 2
    if args.real:
        return real_camera(exe)
    pics = pictures()
    results = []

    def check(name, ok, note):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name:42} {re.sub(r'\\s+', ' ', note)[:120]}", flush=True)

    # --- a name over the head, a box, a question, camera off
    steps = with_picture(exe, pics["scissors"], [
        "put the name Zeke over my head",
        "draw a box around my face",
        "remove the label",
        "how many people do you see on camera?",
        "close the camera",
    ])
    by = {p: (tier, said, err, s) for p, tier, said, err, s in steps}
    tier, said, err, s = by.get("put the name Zeke over my head", ("", "", "missing", 0))
    check("name over the head", tier == "camera" and said == "Zeke is over your head", f"{s:.1f}s {said or err}")
    tier, said, err, s = by.get("draw a box around my face", ("", "", "missing", 0))
    check("box around the face", said == "Box is on your face", f"{s:.1f}s {said or err}")
    tier, said, err, s = by.get("remove the label", ("", "", "missing", 0))
    check("label removed", said == "Label removed", f"{s:.1f}s {said or err}")
    tier, said, err, s = by.get("how many people do you see on camera?", ("", "", "missing", 0))
    check("a question about the camera", tier == "camera" and bool(re.search(r"\b(one|1|a (woman|person))\b", said.lower())),
          f"{s:.1f}s {said or err}")
    tier, said, err, s = by.get("close the camera", ("", "", "missing", 0))
    check("camera off", said == "Camera off" and not camera_window(), f"{s:.1f}s {said or err}")

    # --- rock paper scissors: the hand in the picture is the hand that is read
    for kind in ("rock", "paper", "scissors"):
        (prompt, tier, said, err, s), = with_picture(exe, pics[kind], ["play rock paper scissors"])
        m = re.match(r"You: (\w+)\. Clippy: (\w+)\. (You win|Clippy wins|Tie)\.", said)
        beats = {"rock": "scissors", "paper": "rock", "scissors": "paper"}
        right = bool(m) and m.group(1) == kind and m.group(3) == (
            "Tie" if m.group(2) == kind else "You win" if beats[kind] == m.group(2) else "Clippy wins")
        check(f"rock paper scissors: {kind}", tier == "camera" and right, f"{s:.1f}s {said or err}")
    (prompt, tier, said, err, s), = with_picture(exe, pics["nohand"], ["play rock paper scissors"])
    check("rock paper scissors: no hand", "no hand was seen" in err, f"{s:.1f}s {said or err}")

    # --- games nobody wrote code for: the model plans them from the sentence
    os.environ["CLIPPY_WATCH_SECS"] = "8"
    (prompt, tier, said, err, s), = with_picture(exe, pics["scissors"], ["let's play odds and evens"])
    check("a new game: odds and evens", tier == "camera" and bool(
        re.match(r"You: even\. Clippy: (odd|even)\. (You win|Clippy wins|Tie)\.", said)), f"{s:.1f}s {said or err}")
    (prompt, tier, said, err, s), = with_picture(exe, pics["scissors"], ["tell me when I hold up two fingers"])
    nothing = lambda text: "not seen" in text or text.endswith(": 0")
    check("watch: it happens", tier == "camera" and bool(said) and not nothing(said), f"{s:.1f}s {said or err}")
    (prompt, tier, said, err, s), = with_picture(exe, pics["nohand"], ["tell me when I hold up two fingers"])
    check("watch: it does not happen", tier == "camera" and nothing(said), f"{s:.1f}s {said or err}")
    (prompt, tier, said, err, s), = with_picture(exe, pics["paper"], ["let's play simon says"])
    check("a new game: simon says", tier == "camera" and "Clippy wins" in said, f"{s:.1f}s {said or err}")
    os.environ.pop("CLIPPY_WATCH_SECS", None)

    print(f"\n{sum(results)}/{len(results)} passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())

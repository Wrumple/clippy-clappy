"""Clippy Clappy's ears: the microphone to words, offline, with Whisper (faster-whisper).

    python ears.py <model folder>                listen until stdin closes, a JSON line per event
    python ears.py <model folder> a.wav b.wav    read these files instead (tests)

{"ready": "<mic>"}, {"heard": "...", "ms": 412}, {"error": "..."}. Started and ended by
src/voice.rs; a closed stdin ends it, so it never outlives the program. Audio is never saved.
"""
import collections
import ctypes
import json
import os
import queue
import sys
import threading
import time

os.environ.setdefault("KMP_BLOCKTIME", "0")  # idle worker threads sleep, they do not spin

RATE = 16000
BLOCK = 1600  # 0.1 s
PRE_ROLL = 5  # blocks kept from before the first sound of a voice
END_QUIET = 7  # blocks of quiet that end a sentence
LONGEST = 120  # blocks: a command is no speech
WINDOW = 14  # seconds Whisper looks at (30 by default: twice the wait for nothing)
# The names Whisper has to know: without them "Clippy" is "clip he" and Edge is "age".
NAMES = "Hey Clippy, open YouTube. Clippy, open Edge, Spotify, Discord, Steam, Notepad."


def tell(**event):
    print(json.dumps(event), flush=True)


class Reader:
    def __init__(self, folder):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(folder, device="cpu", compute_type="int8", cpu_threads=min(6, max(2, (os.cpu_count() or 4) // 2)),
                                  local_files_only=True)

    def read(self, audio):
        parts, _ = self.model.transcribe(
            audio, beam_size=1, language="en", temperature=0, initial_prompt=NAMES, chunk_length=WINDOW,
            without_timestamps=True, condition_on_previous_text=False)
        # What Whisper makes of a cough or a fan is a guess it does not believe itself.
        sure = [p.text for p in parts if p.no_speech_prob < 0.6 and p.avg_logprob > -1.0]
        return " ".join("".join(sure).split())


class Sentences:
    """Blocks of sound in, whole sentences out. `voice(audio)` says how much of it is a voice."""

    def __init__(self, voice):
        self.voice = voice
        self.recent = collections.deque(maxlen=PRE_ROLL)
        self.blocks = []
        self.quiet = 0
        self.inside = False

    def push(self, block):
        self.recent.append(block)
        import numpy as np

        speaking = self.voice(np.concatenate(self.recent)) > 0.5
        if not self.inside:
            if speaking:
                self.inside, self.quiet, self.blocks = True, 0, list(self.recent)
            return None
        self.blocks.append(block)
        self.quiet = 0 if speaking else self.quiet + 1
        # A voice is still in the last half second looked at when it has just stopped.
        if self.quiet >= max(1, END_QUIET - PRE_ROLL + 1) or len(self.blocks) >= LONGEST:
            said, self.inside, self.blocks = np.concatenate(self.blocks), False, []
            self.recent.clear()
            return said
        return None


def voice_meter():
    from faster_whisper.vad import get_vad_model
    import numpy as np

    model = get_vad_model()

    def meter(audio):
        if float(np.abs(audio).max(initial=0.0)) < 0.002:
            return 0.0  # silence costs nothing
        short = len(audio) % 512
        return float(np.max(model(np.pad(audio, (0, 512 - short if short else 0)))))

    return meter


def listen(reader):
    import sounddevice as sd

    blocks = queue.Queue()
    stream = sd.InputStream(samplerate=RATE, channels=1, dtype="float32", blocksize=BLOCK,
                            callback=lambda data, *_: blocks.put(data[:, 0].copy()))
    ended = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.buffer.read(), ended.set()), daemon=True).start()
    sentences = Sentences(voice_meter())
    with stream:
        tell(ready=str(sd.query_devices(stream.device)["name"]))
        while not ended.is_set():
            try:
                block = blocks.get(timeout=0.25)
            except queue.Empty:
                if not stream.active:
                    raise RuntimeError("the microphone went away")
                continue
            said = sentences.push(block)
            if said is not None:
                t = time.perf_counter()
                words = reader.read(said)
                if words:
                    tell(heard=words, ms=round((time.perf_counter() - t) * 1000))


def main():
    if os.name == "nt":
        # A sentence is read ahead of builds and other busy work, or it takes many seconds.
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x80)
    try:
        reader = Reader(sys.argv[1])
        if len(sys.argv) == 2:
            listen(reader)
            return
        from faster_whisper.audio import decode_audio
        import numpy as np

        meter = voice_meter()
        for path in sys.argv[2:]:
            sound = np.concatenate([np.zeros(RATE), decode_audio(path), np.zeros(2 * RATE)]).astype(np.float32)
            sentences, words, t = Sentences(meter), [], time.perf_counter()
            for at in range(0, len(sound) - BLOCK, BLOCK):
                said = sentences.push(sound[at:at + BLOCK])
                if said is not None:
                    words.append(reader.read(said))
            tell(heard=" / ".join(words), ms=round((time.perf_counter() - t) * 1000), file=path)
    except Exception as e:  # whatever it is, the person gets a sentence instead of silence
        tell(error=f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
    os._exit(0)  # a reader thread blocked on stdin holds the exit up

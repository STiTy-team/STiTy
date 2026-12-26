"""Microphone hint on dev recordings, clean and made worse on purpose, raw vs held. CPU only. usage: WAV..."""
import sys, wave
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.components.telemetry.acoustic import AcousticTelemetryBus

CHUNK = 3200
def db(v): return 10 ** (v / 20)
def noisy(x, snr):
    active = np.sqrt(np.mean(x[np.abs(x) > .02] ** 2))
    return x + np.random.default_rng(0).normal(0, active / db(snr), len(x)).astype(np.float32)
CASES = {"clean": lambda x: x, "-6dB": lambda x: x * db(-6), "-12dB": lambda x: x * db(-12), "-20dB": lambda x: x * db(-20),
         "noise snr10": lambda x: noisy(x, 10), "noise snr5": lambda x: noisy(x, 5), "noise snr0": lambda x: noisy(x, 0),
         "gain +12dB": lambda x: x * db(12), "gain +24dB": lambda x: x * db(24)}

class Held:
    def __init__(self, size=25, on=.6, off=.2): self.h = deque(maxlen=size); self.on, self.off, self.size, self.cur = on, off, size, ""
    def add(self, hint):
        self.h.append(hint); share = Counter(self.h)
        if self.cur and share[self.cur] < self.off * self.size: self.cur = ""
        top, n = max(((k, v) for k, v in share.items() if k), key=lambda kv: kv[1], default=("", 0))
        if top and n >= self.on * self.size: self.cur = top
        return self.cur

def run(job):
    path, case = job
    with wave.open(path) as w: x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    x = np.clip(CASES[case](x), -1, 1); bus = AcousticTelemetryBus(); held = Held()
    raw, shown, first = [], [], None
    for i in range(0, len(x) - CHUNK, CHUNK):
        raw.append(bus.observe(x[i:i + CHUNK]).coach_hint); shown.append(held.add(raw[-1]))
        if first is None and shown[-1]: first = round(i / 16000, 1)
    ch = lambda s: sum(a != b for a, b in zip(s, s[1:]))
    share = lambda s: {k: f"{v / len(s):.0%}" for k, v in Counter(s).items() if k}
    return case, Path(path).stem, share(raw), ch(raw), share(shown), ch(shown), first

if __name__ == "__main__":
    print("case | file | raw share | raw changes | held share | held changes | first shown s")
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(run, [(p, c) for c in CASES for p in sys.argv[1:]]): print(*r, sep=" | ", flush=True)

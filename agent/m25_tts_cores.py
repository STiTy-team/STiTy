"""First-clause voice latency: slow cores vs any core, at several thread counts, taking turns. CPU only."""
import os, sys, time, statistics as st
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.components.tts.client import SubprocessTtsClient
PY = sys.argv[1]
TEXTS = [("en", "Shall we meet near Euljiro at three thirty,"), ("ko", "네, 좋아요. 오후 3시 30분에 을지로에서 만나요."), ("en", "Okay, that works.")]
arms = {f"{'slow' if pin else 'any'} cores, {n} threads": SubprocessTtsClient(threads=n, pin_ecores=pin, python_bin=PY) for pin in (True, False) for n in (2, 4, 6)}
for c in arms.values(): c.start(); c.synthesize("Warm up.", lang="en")
times = {k: [] for k in arms}
print("load before", os.getloadavg())
for _ in range(5):
    for lang, text in TEXTS:
        for k, c in arms.items():
            t = time.perf_counter(); c.synthesize(text, lang=lang, speed=1.15, sample_rate=24000, tail_sec=.25); times[k].append((time.perf_counter() - t) * 1e3)
print("load after", os.getloadavg())
for k, v in times.items(): print(f"{k:24s} median {st.median(v):6.0f} ms  p90 {sorted(v)[int(.9*len(v))]:6.0f}  max {max(v):6.0f}")
for c in arms.values(): c.close()

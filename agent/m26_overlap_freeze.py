"""Speaker labels with the overlap freeze really running, against today's worker where it never loads. CPU only.

usage (cohere venv, from the repo root): python agent/m26_overlap_freeze.py northstar calm chaos
"""
import sys
from functools import partial
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m18_speaker_eval as m18  # noqa: E402
from core.components.overlap.powerset import PowersetOverlapDetector  # noqa: E402
from core.components.transcription.cohere.speaker import OnlineSpeakerTracker  # noqa: E402

SR, detector, seen, frozen = 16000, PowersetOverlapDetector(num_threads=1), [0], [0]

def frozen_replay(conv, emb, shift, window=20.0):
    steps = [{**s, "t": max(s["start"] + 0.1, s["t"] + shift)} for s in conv["steps"]]
    ends = iter([s for s in steps if s["words"][1] > s["words"][0]])
    tracker = OnlineSpeakerTracker(threshold=0.38); assign = tracker.assign_vector
    def guarded(vec, learn=False, **kw):
        if learn:
            s = next(ends)
            audio = conv["audio"][round(max(s["start"], s["t"] - window) * SR): round(s["t"] * SR)]
            over = detector.detect(np.asarray(audio, np.float32)).overlap
            seen[0] += 1; frozen[0] += over; learn = not over
        return assign(vec, learn=learn, **kw)
    tracker.assign_vector = guarded
    return m18.replay({**conv, "steps": steps}, emb, tracker)

for name in sys.argv[1:]:
    emb, convs = m18.Embeddings(name), m18.load_set(name)
    ways = {"overlap never runs (today)": m18.shipped, "overlap freeze, whole window": frozen_replay, "overlap freeze, last 3 s": partial(frozen_replay, window=3.0)}
    for way, label in ways.items():
        seen[0] = frozen[0] = 0
        per = {c["name"]: [m18.score(c["lines"], label(c, emb, d)) for d in m18.SHIFTS] for c in convs}
        n = sum(ms[0]["n"] for ms in per.values()); total = {k: sum(m[k] for ms in per.values() for m in ms) / len(m18.SHIFTS) for k in ("right", "wrong")}
        print(f"{name:10} {way:30} right {total['right']:.1f}/{n} wrong {total['wrong']:.1f}  frozen {frozen[0]}/{seen[0]}  " + " ".join(f"{c}:{np.mean([m['right'] for m in ms]):.1f}" for c, ms in per.items()), flush=True)

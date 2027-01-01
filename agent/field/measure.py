"""Measure overlap, level and background of every excerpt (CPU); writes DATA_DIR/measured.json.

usage: measure.py DATA_DIR REPO_ROOT
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR, WINDOW_SEC, FRAME = 16000, 4.0, 320


def db(power):
    return round(float(10 * np.log10(max(power, 1e-10))), 1)


def main():
    data = Path(sys.argv[1])
    sys.path.insert(0, sys.argv[2])
    from core.components.overlap.powerset import PowersetOverlapDetector
    detector = PowersetOverlapDetector()
    if not detector.available:
        raise SystemExit("the overlap detector could not be loaded")
    out = {}
    for path in sorted((data / "turns").glob("*.json")):
        turns = json.loads(path.read_text())["turns"]
        audio = sf.read(str(data / "audio" / f"{path.stem}.wav"), dtype="float32")[0]
        step = int(WINDOW_SEC * SR)
        overlap = [detector.detect(audio[k:k + step]) for k in range(0, max(1, len(audio) - step // 2), step)]
        talk = np.zeros(len(audio), bool)
        for a, b in turns:
            talk[int(a * SR):int(b * SR)] = True
        frames = len(audio) // FRAME
        power = np.mean(audio[:frames * FRAME].reshape(-1, FRAME) ** 2, axis=1)
        inside = talk[:frames * FRAME:FRAME]
        out[path.stem] = {
            "overlap_windows": round(float(np.mean([e.overlap for e in overlap])), 3),
            "speech_share": round(float(inside.mean()), 3),
            "speech_db": db(np.mean(power[inside])) if inside.any() else None,
            "background_db": db(np.percentile(power, 10)),
            "short_turns": sum(b - a < 1.5 for a, b in turns),
            "turns": len(turns),
        }
    (data / "measured.json").write_text(json.dumps(out, indent=1))
    print(len(out), "recordings measured")


main()

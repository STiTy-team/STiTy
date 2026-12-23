"""What separates real commits from hallucinated ones: recognizer score, voice detector, loudness, noise. CPU only.
Real = the words match what was said nearby; false = they match nothing said nearby.
usage: uv run --project bench python agent/gate_features.py OUT.jsonl"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from silero_vad import load_silero_vad

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "agent"))
from front_lab_dsp import SR, read_wav  # noqa: E402

torch.set_num_threads(4)
D = ROOT.parent / "datasets/northstar-chaos"
norm = lambda s: re.sub(r"[\W_]", "", s.lower())


def miss(hyp, ref):
    prev = [0] * (len(ref) + 1)
    for i, r in enumerate(hyp, 1):
        cur = [i]
        for j, h in enumerate(ref, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return min(prev) / max(1, len(hyp))


vad = load_silero_vad()


def voice(x):
    vad.reset_states()
    n = len(x) // 512
    with torch.no_grad():
        return np.array([vad(torch.from_numpy(x[i * 512:(i + 1) * 512].copy()), SR).item() for i in range(n)])


turns = {}
for t in map(json.loads, open(D / "manifest.jsonl")):
    turns.setdefault(t["group"], []).append(t)
run = sorted(glob.glob(str(ROOT / "agent/runs/*MIXED-chaos-fast")))[-1]
with open(sys.argv[1], "w") as f:
    for item in map(json.loads, open(f"{run}/items.jsonl")):
        g = item["id"]
        x = read_wav(D / f"audio/{g}.wav")
        p = voice(x)
        db = 10 * np.log10(np.mean(x[: len(x) // 512 * 512].reshape(-1, 512) ** 2, 1) + 1e-10)
        before = 0.0
        for r in item["records"]:
            if r["type"] != "transcribed" or not norm(r["original"]):
                continue
            at = r["decision_audio_sec"]
            a, b = max(before - 1.0, at - 12, 0), at
            before = at
            i, j = int(a * SR / 512), min(len(p), int(b * SR / 512))
            if j - i < 10:
                continue
            near = " ".join(t["reference"]["transcript"] for t in turns[g] if t["offset"] < at and t["offset"] + t["duration"] > at - 14)
            wrong = miss(norm(r["original"]), norm(near)) if near else 1.0
            past = db[max(0, j - 1900):j]
            seg, sp = db[i:j], np.sort(p[i:j])[::-1]
            f.write(json.dumps({"id": g, "at": at, "lang": r["language"], "conf": r["confidence"], "wrong": round(wrong, 2),
                                "voice_peak": round(float(sp[:15].mean()), 3), "voice_share": round(float((p[i:j] > .5).mean()), 3),
                                "loud": round(float(np.percentile(seg, 85) - np.percentile(past, 95)), 1),
                                "over_noise": round(float(np.percentile(seg, 85) - np.percentile(past, 10)), 1),
                                "text": r["original"][:80]}, ensure_ascii=False) + "\n")

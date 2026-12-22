"""Speaker -> language dictionary as a prior on the detector, simulated turn by turn on northstar-chaos (CPU only).

usage: python agent/speaker_prior.py agent/asrlab/race.jsonl
Turns are cut at their true borders, so this is the best case for the voice match.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import torchaudio.compliance.kaldi as kaldi

DATA = Path(__file__).resolve().parent.parent.parent / "datasets/northstar-chaos"
race = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
rows = [json.loads(l) for l in open(DATA / "manifest.jsonl")]
opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
net = ort.InferenceSession(str(Path.home() / ".cache/stity_models/campplus_voxceleb_16k.onnx"), opts, providers=["CPUExecutionProvider"])


def embed(r):
    x = sf.read(DATA / r["audio"], start=int(r["offset"] * 16000), frames=int(r["duration"] * 16000), dtype="float32")[0]
    f = kaldi.fbank(torch.from_numpy(x)[None] * 32768, num_mel_bins=80, sample_frequency=16000, dither=0.0)
    f = (f - f.mean(0)).numpy()[None]
    e = net.run(None, {net.get_inputs()[0].name: f})[0][0]
    return e / np.linalg.norm(e)


vec = {r["id"]: embed(r) for r in rows}
groups = defaultdict(list)
for r in rows:
    groups[r["group"]].append(r)
same, diff = defaultdict(list), defaultdict(list)
for g, turns in groups.items():
    for i, a in enumerate(turns):
        for b in turns[:i]:
            if "guest" in a["tags"] and "guest" in b["tags"]:
                continue
            (same if a["speaker"] == b["speaker"] else diff)[g[:-2]].append(float(vec[a["id"]] @ vec[b["id"]]))
for k in ("calm", "chaos"):
    s, d = np.array(same[k]), np.array(diff[k])
    print(k, "same voice", np.percentile(s, (10, 50, 90)).round(2), "different voice", np.percentile(d, (10, 50, 90)).round(2),
          "chance same ranks above different", round(float((s[:, None] > d[None]).mean()), 3))


def simulate(threshold, weight, learn_margin=4.0, oracle=False):
    ok, fixed, broken = Counter(), [], []
    for g, turns in groups.items():
        book = []
        for r in turns:
            lid, v = race[r["id"]]["lid"], vec[r["id"]]
            entry = None
            if oracle:
                entry = next((b for b in book if b["who"] == r["speaker"]), None)
            elif book:
                near = max(book, key=lambda b: float(b["sum"] @ v) / np.linalg.norm(b["sum"]))
                if float(near["sum"] @ v) / np.linalg.norm(near["sum"]) >= threshold:
                    entry = near
            score = dict(lid)
            if entry and weight:
                n = sum(entry["langs"].values())
                score = {k: s + weight * math.log((entry["langs"][k] + 0.1) / (n + 1.4)) for k, s in lid.items()}
            pick, plain = max(score, key=score.get), max(lid, key=lid.get)
            who = "guest" if "guest" in r["tags"] else "host"
            ok[g[:-2], who, pick == r["src_lang"]] += 1
            if plain != pick:
                (fixed if pick == r["src_lang"] else broken if plain == r["src_lang"] else []).append(r["id"])
            top = sorted(lid.values())
            if top[-1] - top[-2] >= learn_margin:
                if entry is None:
                    entry = {"who": r["speaker"], "sum": np.zeros_like(v), "langs": Counter()}
                    book.append(entry)
                entry["sum"] = entry["sum"] + v
                entry["langs"][plain] += 1
    cells = [f"{k} {w} {ok[k, w, True] / (ok[k, w, True] + ok[k, w, False]):.1%}" for k in ("calm", "chaos") for w in ("host", "guest")]
    return "  ".join(cells) + f"  fixed {len(fixed)} broke {len(broken)} {broken[:4]}"


print("no dictionary          ", simulate(2, 0))
for t in (0.3, 0.4, 0.5, 0.6):
    for w in (1.0, 2.0):
        print(f"match>{t} weight {w}   ", simulate(t, w))
for w in (1.0, 2.0):
    print(f"true voice   weight {w} ", simulate(0, w, oracle=True))

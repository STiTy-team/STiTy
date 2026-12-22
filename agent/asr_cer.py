"""Filler-free, space-free CER of asrlab keys on dev spans, with a paired bootstrap against the first key.
usage: python agent/asr_cer.py KEY [KEY ...]"""
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILL = {"어", "음", "아", "뭐", "이제", "그", "막", "네", "응", "약간", "좀", "uh", "um", "ah", "oh"}


def norm(s):
    return "".join(w for w in re.sub(r"[^\w\s]", "", s.lower()).split() if w not in FILL)


def ed(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1):
            q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]


keys = sys.argv[1:]
for name, folder in (("ns", "northstar-260928"), ("v3", "northstar-v3")):
    ref = {r["id"]: r["reference"]["transcript"] for r in map(json.loads, (ROOT.parent / "datasets" / folder / "manifest.jsonl").open())}
    rows = [json.loads(l) for l in (ROOT / f"agent/asrlab/{name}.jsonl").open()]
    for lang in ("ko", "en"):
        part = [r for r in rows if r["lang"] == lang]
        if not part:
            continue
        n = [len(norm(ref[r["id"]])) for r in part]
        e = {k: [ed(norm(ref[r["id"]]), norm(r[k])) for r in part] for k in keys}
        rng = random.Random(0)
        for k in keys:
            d = []
            for _ in range(1000):
                s = rng.choices(range(len(part)), k=len(part))
                d.append(sum(e[k][i] - e[keys[0]][i] for i in s) / max(1, sum(n[i] for i in s)))
            d.sort()
            print(f"{name} {lang} n={len(part)} {k}: {sum(e[k]) / sum(n):.4f}  vs {keys[0]} [{d[25]:+.4f}, {d[974]:+.4f}]")

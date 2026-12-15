#!/usr/bin/env python3
"""Pooled paired bootstrap of COMET (sentences) and WER (items) over several base/cand run pairs.

usage: python3 -I agent/sb/pooled.py BASE1 CAND1 [BASE2 CAND2 ...]
"""
import json
import random
import sys
from pathlib import Path


def jsonl(p):
    return [json.loads(l) for l in open(p)]


def boot(pairs, n=2000):
    rng = random.Random(0)
    d = [y - x for x, y in pairs]
    m = sum(d) / len(d)
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return round(m, 4), [round(bs[int(.025 * n)], 4), round(bs[int(.975 * n) - 1], 4)]


args = sys.argv[1:]
comet, wer = [], []
for b, c in zip(args[::2], args[1::2]):
    sa, sb = jsonl(Path(b) / "comet_scores.jsonl"), jsonl(Path(c) / "comet_scores.jsonl")
    comet += [(x["comet"], y["comet"]) for x, y in zip(sa, sb)]
    ia = {r["id"]: r for r in jsonl(Path(b) / "items.jsonl")}
    ib = {r["id"]: r for r in jsonl(Path(c) / "items.jsonl")}
    wer += [(float(ia[i]["wer"]), float(ib[i]["wer"])) for i in ia if ia[i].get("wer") is not None and i in ib]
print(json.dumps({"comet": {"n": len(comet), "delta_ci": boot(comet)}, "wer": {"n": len(wer), "delta_ci": boot(wer)}}))

"""Spoken, unclear and silent lines of a northstar-chaos run, split by whether the words match what was said nearby.
usage: python agent/outcome_report.py RUN [--show]"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
turns = [json.loads(line) for line in open(ROOT.parent / "datasets/northstar-chaos/manifest.jsonl")]


def norm(text):
    return re.sub(r"[\W_]", "", text.lower())


def miss(hyp, ref):
    prev = [0] * (len(ref) + 1)
    for i, r in enumerate(hyp, 1):
        cur = [i]
        for j, h in enumerate(ref, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return min(prev) / max(1, len(hyp))


table = Counter()
for item in map(json.loads, open(f"{sys.argv[1]}/items.jsonl")):
    if not item["id"].startswith("chaos"):
        continue
    said = {}
    for r in item["records"]:
        if r["type"] != "translated":
            continue
        if not r["original"]:
            said["draft"] = True
            continue
        at = r["decision_audio_sec"]
        near = "".join(norm(t["reference"]["transcript"]) for t in turns if t["group"] == item["id"] and at - 25 < t["offset"] + t["duration"] and t["offset"] < at)
        wrong = miss(norm(r["original"]), near)
        truth = "real" if wrong <= 0.35 else "false" if wrong >= 0.6 else "garbled"
        outcome = "unclear" if r.get("unclear") else "spoken" if r["translation"] or said.pop("draft", False) else "silent"
        table[truth, outcome] += 1
        if "--show" in sys.argv and (truth, outcome) not in {("real", "spoken"), ("false", "silent")}:
            print(f"{truth:8s}{outcome:8s}{item['id']} {at:5.1f} {wrong:.2f} {r['original'][:110]} => {(r['translation'] or '')[:110]}")
for truth in ("real", "garbled", "false"):
    print(truth, {o: table[truth, o] for o in ("spoken", "unclear", "silent")})

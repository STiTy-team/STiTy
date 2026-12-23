"""Replay of the newcomer rule on finished runs: a language not heard yet must arrive in a confident line of some length.
usage: python agent/newcomer.py RUN [RUN ...] [--show]"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT.parent / "datasets"
turns = {}
for name in ("northstar-chaos", "northstar-260928"):
    for t in map(json.loads, open(D / name / "manifest.jsonl")):
        turns.setdefault(t["group"], []).append(t)


def size(text):
    wide = len(re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]", text))
    return wide / 2 if wide else len(text.split())


for run in [a for a in sys.argv[1:] if "/" in a]:
    items = [json.loads(l) for l in open(f"{run}/items.jsonl")]
    print(f"\n{run}")
    for need in (-0.2, -0.25, -0.3):
        for words in (1, 2, 3):
            right, wrong, shown = 0, 0, []
            for item in items:
                known, spoken = set(), [t for t in turns.get(item["id"], [])]
                for x in item["records"]:
                    if x["type"] != "transcribed" or x.get("confidence") is None:
                        continue
                    c, lang, at = x["confidence"], x["language"], x["decision_audio_sec"]
                    if c < -0.5 or lang in known or not lang:
                        continue
                    if c >= need and size(x["original"]) >= words:
                        known.add(lang)
                        continue
                    near = {t["src_lang"] for t in spoken if t["offset"] < at and t["offset"] + t["duration"] > at - 8}
                    ok = lang in near
                    right += ok
                    wrong += not ok
                    shown.append(f"    {'REAL ' if ok else 'false'} {item['id']} {at:.0f}s {lang} {c} {x['original'][:90]}")
            print(f"  need {need} words {words}: silences {wrong} lines in a language nobody spoke, {right} in a spoken one")
            if "--show" in sys.argv and need == -0.25 and words == 2:
                print("\n".join(shown))

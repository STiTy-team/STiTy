"""Which finished-run lines the guest rules would silence. usage: uv run --project bench python agent/guest_replay.py FIRST LATER"""
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.components.registry import Transcribed  # noqa: E402
from core.pipeline.revise import RevisingCascadePipeline as P  # noqa: E402

first, later = map(float, sys.argv[1:3])


def spoken(lines, **s):
    p = P.__new__(P)
    p.settings = P.validate({"min_confidence": -0.5, **s})
    p.said_so_far, p.met_languages = [], frozenset({"ko", "en"})
    p.home_languages, out = p.met_languages, []
    for text, lang, conf in lines:
        item = Transcribed(text, lang, "dot", 1.0, 0.0, conf)
        out.append(not (p._is_doubtful(text, conf, []) or p._is_unproven(item, p.met_languages)))
        p._remember(item, text)
    return out


groups = {}
for run in glob.glob("agent/runs/*MIXED-chaos-fast") + glob.glob("agent/runs/*RT-MIXED-ns_devlong") + sorted(glob.glob("agent/runs/*SPK25-v3_devlong-fast"))[-1:]:
    for i in map(json.loads, open(f"{run}/items.jsonl")):
        groups[f"{run.split('/')[-1][12:30]} {i['id']}"] = [(r["original"], r["language"], r.get("confidence")) for r in i["records"] if r["type"] == "transcribed"]
for r in map(json.loads, open("agent/asrlab/background.jsonl")):
    if r["background"]:
        groups.setdefault("BACKGROUND " + r["scene"], []).append((r["text"], r["lang"], r["conf"]))
count = [0, 0]
for name, lines in groups.items():
    old, new = spoken(lines, newcomer_confidence=-0.25), spoken(lines, newcomer_confidence=first, guest_confidence=later)
    if name.startswith("BACKGROUND"):
        count = [count[0] + sum(old), count[1] + sum(new)]
    for (text, lang, conf), a, b in zip(lines, old, new):
        if a != b:
            print(f"{name:32s} {lang} {conf} {text[:70]}")
print("background lines spoken", count[0], "->", count[1])

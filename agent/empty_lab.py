"""Where do sentences without a translation come from? Lengths, times and flags only, never text (safe for held-out scenes).
usage (bench env): python agent/empty_lab.py RUN [RUN ...]"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.metrics.translation import translation_sentences  # noqa: E402

for run in sys.argv[1:]:
    target = json.load(open(run + "/summary.json"))["config"]["target"]
    print("==", run.split("/")[-1])
    for row in map(json.loads, open(run + "/items.jsonl")):
        s = translation_sentences([row], target)
        t = [r for r in row["records"] if r["type"] == "translated"]
        lost = [r for r in t if r.get("original") and not r.get("translation")]
        print(row["id"], "sentences", len(s), "empty", [(i, len(x["ref"].split())) for i, x in enumerate(s) if not x["mt"]], "| mt/ref words", [f"{len(x['mt'].split())}/{len(x['ref'].split())}" for x in s])
        print("   lines", len(t), "without translation", [(round(r.get("decision_audio_sec") or r.get("audio") or 0, 1), len(r["original"].split()), r.get("language"), r.get("confidence"), r.get("unclear")) for r in lost])

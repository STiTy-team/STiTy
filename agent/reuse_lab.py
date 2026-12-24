"""How often is a finished line's translation ready when the line is cut? Live runs, dev only.
usage: python3 -I agent/reuse_lab.py RUN [RUN ...]"""
import json
import re
import sys
from collections import Counter
from statistics import mean

END = re.compile(r"[.?!。？！]$")
for run in sys.argv[1:]:
    ready, waits, why = 0, [], Counter()
    lost = Counter()
    for item in map(json.loads, open(run + "/items.jsonl")):
        partials = []
        cuts = {}
        for r in item["records"]:
            if r["type"] == "partial":
                partials.append(r)
            elif r["type"] == "transcribed":
                cuts[r["original"], r["decision_audio_sec"]] = (r, partials)
                partials = []
            elif r["type"] == "translated" and r["original"] and r["language"] != r["target_lang"] and r["translation"]:
                line, seen = cuts.get((r["original"], r["decision_audio_sec"]), (None, []))
                if line is None:
                    continue
                wait = r["translated_elapsed_sec"] - line["committed_elapsed_sec"]
                if wait < 0.05:
                    ready += 1
                    continue
                waits.append(wait)
                words = line["original"].split()
                same = [p for p in seen if p["text"] == line["original"] or p["text"].startswith(line["original"] + " ")]
                ends = [i for i, w in enumerate(words, 1) if END.search(w) and i >= 4]
                if not same:
                    reason = "exact text never seen before the cut"
                elif len(words) < 4:
                    reason = "line shorter than 4 words"
                elif ends and ends[0] < len(words):
                    reason = "several sentences in the line"
                else:
                    reason = "sentence was seen whole, no finished draft of it"
                    lost["head start available, s"] += line["committed_elapsed_sec"] - same[0]["t"]
                why[reason] += 1
    total = ready + len(waits)
    print(run.split("/")[-1], "lines", total, "ready at the cut", ready, "| others wait", round(mean(waits), 2), "s |", dict(why), {k: round(v / max(1, why["sentence was seen whole, no finished draft of it"]), 2) for k, v in lost.items()})

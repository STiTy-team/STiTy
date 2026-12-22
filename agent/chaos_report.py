"""Per-turn COMET of a northstar-chaos run by version, language and disturbance.
usage: python agent/chaos_report.py RUN [RUN ...] [--show N]"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 0
runs = [a for a in sys.argv[1:] if "/" in a]
turns = [json.loads(l) for l in open(ROOT.parent / "datasets/northstar-chaos/manifest.jsonl")]
turns = sorted((t for t in turns if t["src_lang"] != "en"), key=lambda t: (t["group"], t["offset"]))
table, texts = defaultdict(list), []
for run in runs:
    pairs = [json.loads(l) for l in open(f"{run}/comet_inputs.jsonl")]
    scores = [json.loads(l)["comet"] for l in open(f"{run}/comet_scores.jsonl")]
    assert len(pairs) == len(turns), (len(pairs), len(turns))
    texts.append((pairs, scores))
    cells = defaultdict(list)
    for t, s in zip(turns, scores):
        kind = t["group"][:-2]
        who = "guest" if "guest" in t["tags"] else "host"
        cells[f"{kind} {who} all"].append(s)
        if who == "guest":
            cells[f"{kind} guest {t['src_lang']}"].append(s)
        if kind == "chaos":
            for tag in t["tags"][1:] or ["(undisturbed turn)"]:
                cells[f"chaos tag {tag}"].append(s)
            cells[f"chaos snr {t['scene']['snr_db']:02d} dB"].append(s)
    for k, v in cells.items():
        table[k].append(f"{sum(v) / len(v):.3f}")
        n = len(v)
        table[k + "#"] = [n]
for k in sorted(k for k in table if not k.endswith("#")):
    print(f"{k:28s} n={table[k + '#'][0]:3d}  " + "  ".join(table[k]))
pairs, scores = texts[-1]
for i in sorted(range(len(turns)), key=lambda i: scores[i])[:show]:
    print(f"\n{turns[i]['id']} {turns[i]['src_lang']} {turns[i]['tags']} {turns[i]['scene']} "
          + " -> ".join(f"{s[i]:.2f}" for _, s in texts) + f"\n  SRC {pairs[i]['src'][:140]}\n  REF {pairs[i]['ref'][:140]}")
    for p, _ in texts:
        print(f"  MT  {p[i]['mt'][:200]}")

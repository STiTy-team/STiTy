import json
import sys


def load(run):
    summary = json.load(open(f"{run}/summary.json"))
    items = {r["id"]: r for r in map(json.loads, open(f"{run}/items.jsonl"))}
    return summary, items


runs = [(run, *load(run)) for run in sys.argv[1:]]
base = runs[0][2]
for run, summary, items in runs:
    m = summary["metrics"]
    better = sum(items[i]["wer"] < base[i]["wer"] - 0.005 for i in base)
    worse = sum(items[i]["wer"] > base[i]["wer"] + 0.005 for i in base)
    print(
        run.split("/")[-1].ljust(40),
        *(f"{k} {m[k]:.4f}" for k in ("wer", "cer", "comet") if k in m),
        f"delay {m['longyaal_ms']:.0f}",
        f"real-time {summary['counts']['realtime_factor']:.3f}",
        f"clips better:worse {better}:{worse}",
    )

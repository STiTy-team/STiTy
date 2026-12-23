"""Does silencing a line alone move the delay metric? Blanks lines of a finished run and scores it again.
usage: uv run --project bench python agent/silence_delay.py RUN ITEM LINE [LINE ...]"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.metrics.latency import longyaal  # noqa: E402

run, item, lines = sys.argv[1], sys.argv[2], sys.argv[3:]
row = next(i for i in map(json.loads, open(f"{run}/items.jsonl")) if i["id"] == item)


def blanked(chosen):
    r = copy.deepcopy(row)
    for x in r["records"]:
        if x["type"] == "translated" and x["original"] in chosen:
            x["translation"] = ""
    return r


for name, chosen in [("as it ran", []), *[(f"without {s}", [s]) for s in lines], ("without all", lines)]:
    print(f"{name:32s} delay {longyaal([blanked(chosen)], 'en'):.0f} ms")

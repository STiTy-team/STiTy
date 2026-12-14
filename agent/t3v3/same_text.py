"""Count items whose committed text or translations differ between two runs of the same dataset.

usage: python3 -I agent/t3v3/same_text.py RUN_A RUN_B
"""
import json
import sys
from pathlib import Path


def load(run: str) -> dict:
    rows = {}
    for line in (Path(run) / "items.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows[r["id"]] = (r.get("transcription_output"),
                         [(x.get("original"), x.get("translation")) for x in r.get("records", []) if x["type"] == "translated"])
    return rows


a, b = load(sys.argv[1]), load(sys.argv[2])
diff = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
print(json.dumps({"items": len(a), "differ": len(diff), "ids": diff}))

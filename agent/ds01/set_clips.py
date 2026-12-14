"""Set the excerpt window of each DS-01 video in sources.jsonl (rule: from 90 s, 540 s on dev videos, 420 s on test)."""
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
split = json.loads((Path(__file__).parent / "split.json").read_text())
rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
for r in rows:
    length = 540 if r["id"] in split["dev_videos"] else 420
    r["clip"] = [90, min(90 + length, r["duration"] - 5)]
    r["split"] = "dev" if r["id"] in split["dev_videos"] else "test"
path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
print([(r["id"], r["clip"], r["split"]) for r in rows])

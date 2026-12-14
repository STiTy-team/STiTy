"""Write the northstar-v3 dataset configs (item-level dev/test, longform devlong/testlong, en and ko targets).

usage: python3 -I agent/ds01/write_configs.py $STITY_DATA_ROOT/northstar-v3
Item-level configs list every item of their videos (bench leaves an item without a reference in the target
out of translation scores). Longform configs list every video of their side; bench scores a video's
longform translation only when every one of its sentences has a reference, and the description says which.
"""
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
data = Path(sys.argv[1])
split = json.loads((Path(__file__).parent / "split.json").read_text())
rows = [json.loads(line) for line in (data / "manifest.jsonl").read_text().splitlines() if line.strip()]
SIDE = {"dev": ("dev_videos", "tuning split: the loop may look at these items"),
        "test": ("test_videos", "held-out split: confirm only, never inspect items to tune")}


def has(r, tgt):
    return bool(r["reference"]["translations"].get(tgt))


def dump(name, desc, tags, ids, tgt, longform):
    lines = ["meta:", "  version: 1", f"  description: {json.dumps(desc, ensure_ascii=False)}", f"  tags: [{', '.join(tags)}]", "dataset:",
             "  name: northstar-v3"]
    if longform:
        lines.append("  longform: true")
    lines += [f"  ids: [{', '.join(ids)}]", f"target: {tgt}", ""]
    path = root / "configs" / "datasets" / f"{name}.yml"
    path.write_text("\n".join(lines))
    print(path.name, len(ids))


for side, (key, note) in SIDE.items():
    videos = split[key]
    for tgt in ("en", "ko"):
        items = [r for r in rows if r["group"] in videos]
        full = [v for v in videos if all(has(r, tgt) for r in rows if r["group"] == v)]
        partial = [v for v in videos if v not in full]
        suffix = "" if tgt == "en" else "_ko"
        base = f"northstar-v3_ko+en-{tgt}"
        dump(f"{base}_{side}", f"northstar-v3 (YouTube conversations, human subtitles) {side} videos, item level, "
             f"{tgt} target; items without a human {tgt} reference count for WER only ({note})",
             ["northstar-v3", "youtube", "conversation", "agent", side], [r["id"] for r in items], tgt, False)
        lacking = f"; translation scored only on {', '.join(full)} (bench skips a video with a sentence lacking a " \
                  f"{tgt} reference: {', '.join(partial)})" if partial else ""
        dump(f"{base}_{side}long", f"northstar-v3 {side} videos streamed whole (longform, one session per video), "
             f"{tgt} target{lacking} ({note})",
             ["northstar-v3", "youtube", "conversation", "longform", "agent", side], videos, tgt, True)

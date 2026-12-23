"""Error rates when the inside of each live line is replaced by its second decode. usage: uv run --project bench python agent/redecode_score.py LAB_FILE RUN_DIR [RUN_DIR ...]"""
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

import jiwer


def norm(s):
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())


def merged(live, again):
    a, b = live.split(), again.split()
    blocks = [x for x in SequenceMatcher(None, [norm(w) for w in a], [norm(w) for w in b], autojunk=False).get_matching_blocks() if x.size]
    if not blocks:
        return live
    first, last = blocks[0], blocks[-1]
    return " ".join(a[: first.a] + b[first.b : last.b + last.size] + a[last.a + last.size :])


rows = [json.loads(x) for x in open(sys.argv[1])]
for run in map(Path, sys.argv[2:]):
    refs = {d["id"]: norm(d["reference"]) for d in map(json.loads, (run / "items.jsonl").open())}
    print(run.name)
    for item, ref in refs.items():
        mine = [r for r in rows if r["run"] == run.name and r["id"] == item]
        texts = {"live": [r["live"] for r in mine]}
        for name in ("lead1.5", "lead10"):
            texts[name] = [merged(r["live"], r[name]) for r in mine]
        for name, parts in texts.items():
            hyp = norm(" ".join(parts))
            changed = sum(norm(p) != norm(r["live"]) for p, r in zip(parts, mine))
            print(f"  {item} {name:8} wer {jiwer.wer(ref, hyp):.4f} cer {jiwer.cer(ref.replace(' ', ''), hyp.replace(' ', '')):.4f} lines changed {changed}/{len(mine)}")
    shown = 0
    for r in rows:
        new = merged(r["live"], r["lead10"])
        if r["run"] == run.name and norm(new).replace(" ", "") != norm(r["live"]).replace(" ", "") and shown < 25:
            shown += 1
            print(f"    {r['id']} {r['end']}\n      LIVE  {r['live'][:200]}\n      AGAIN {new[:200]}")

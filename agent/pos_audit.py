"""Korean commits whose last morpheme cannot end a sentence, and sentence ends that sat uncommitted.
usage: uv run --no-project --with kiwipiepy python agent/pos_audit.py RUN [RUN ...]"""
import json
import re
import sys
from collections import Counter

from kiwipiepy import Kiwi

kiwi = Kiwi()
for run in sys.argv[1:]:
    tags, bad, missed, total = Counter(), [], [], 0
    for r in map(json.loads, open(f"{run}/items.jsonl")):
        hard = [x for x in r["records"] if x["type"] == "transcribed" and re.search("[가-힣]", x["original"])]
        for x in hard:
            total += 1
            toks = [t for t in kiwi.tokenize(x["original"]) if t.tag not in ("SF", "SP", "SS", "SE", "SO", "SW")]
            if not toks:
                continue
            last = toks[-1].tag
            tags[last] += 1
            if x["commit_reason"] == "dot" and last[:1] in "JE" and last not in ("EF", "JX"):
                bad.append((last, x["original"][-45:]))
            for a, b in zip(toks, toks[1:]):
                if a.tag == "EF" and b.tag[:1] not in "JEXS" and b.start > a.end:
                    missed.append(x["original"][max(0, a.start - 25):b.start + 12])
    print("\n##", run.split("/")[-1], "ko commits", total, tags.most_common(12))
    print("dot commits ending on a non-final ending/particle:", len(bad), *bad[:25], sep="\n   ")
    print("sentence-final endings passed over inside a commit:", len(missed), *missed[:25], sep="\n   ")

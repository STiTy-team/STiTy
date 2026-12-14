"""AS-01: dot commits that the offline decode does not end a sentence at, and what accepted the period.

usage: python3 -I agent/as01_boundaries.py agent/as01/audit_dev.json RUN_DIR agent/as01/offline_dev.jsonl
A commit boundary is false when the offline decode of the same span has no [.?!] on the aligned word.
'endpoint' means the word carrying the period was accepted by an endpoint step (all words taken
without agreement after 0.6 s of trailing low energy); 'agreed' means by LocalAgreement.
"""
import difflib
import json
import re
import sys
from collections import Counter

PUNCT = re.compile(r"[^\w%]+")
END = re.compile(r"[.?!。？！]$")


def toks(words):
    out = []
    for w in words:
        n = PUNCT.sub("", w.lower())
        if n:
            out.append((n, w))
    return out


audit = json.load(open(sys.argv[1]))["runs"][sys.argv[2]]
offline = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[3])}
stats, examples = Counter(), []
for r in audit["rows"]:
    commits = [c for c in r["commits"]]
    st, bounds = [], []
    for reason, text, _ in commits:
        st += toks(text.split())
        bounds.append((len(st), reason))
    off = toks(offline[r["id"]]["offline_vad"]["words"])
    sm = difflib.SequenceMatcher(None, [t[0] for t in off], [t[0] for t in st], autojunk=False)
    jmap = {}
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        for k in range(j2 - j1):
            jmap[j1 + k] = min(i1 + k, i2 - 1) if i2 > i1 else None
    period_by = {}
    for e in offline[r["id"]]["replay"]["events"]:
        if e["ev"] == "step":
            for w in e["new_final"]:
                if END.search(w):
                    period_by.setdefault(PUNCT.sub("", w.lower()), "endpoint" if e["endpoint"] else ("close" if e["last"] else "agreed"))
    for j, reason in bounds[:-1]:
        if reason != "dot" or j == 0:
            continue
        stats["dot_boundaries"] += 1
        i = jmap.get(j - 1)
        ok = i is not None and END.search(off[i][1])
        if ok:
            continue
        nxt = jmap.get(j)
        midword = i is not None and nxt is not None and i == nxt
        by = period_by.get(st[j - 1][0], "?")
        stats["false"] += 1
        stats[f"false_by_{by}"] += 1
        stats["false_midword"] += midword
        examples.append((r["id"], by, midword, " ".join(t[1] for t in st[max(0, j - 3):j]) + " | " + " ".join(t[1] for t in st[j:j + 3])))
print(dict(stats))
for e in examples:
    print(e)

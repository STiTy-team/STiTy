"""Side by side: lines of dev runs whose translation was spoken in different pieces. usage: python agent/pieces_report.py BASE CAND [MAX]"""
import json
import sys


def lines(path):
    out = {}
    for item in map(json.loads, open(path + "/items.jsonl")):
        pieces = []
        for r in item["records"]:
            if r["type"] == "translated":
                if r["translation"]:
                    pieces.append(r["translation"])
                if r["original"]:
                    out.setdefault((item["id"], r["original"]), pieces)
                    pieces = []
    return out


a, b = lines(sys.argv[1]), lines(sys.argv[2])
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 40
print("pieces beyond the first", *(sum(max(0, len(p) - 1) for p in x.values()) for x in (a, b)))
changed = [k for k in b if k in a and len(b[k]) > 1 and a[k] != b[k]]
print("shared lines", len(set(a) & set(b)), "spoken early and different", len(changed))
for k in changed[:limit]:
    print("SRC", k[1][:200], "\n  OLD", " | ".join(a[k])[:300], "\n  NEW", " | ".join(b[k])[:300])

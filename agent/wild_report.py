"""Street recordings without references, two transcriber runs side by side. usage: python agent/wild_report.py BASE.jsonl CAND.jsonl [--show]"""
import json
import sys
from collections import Counter, defaultdict


def load(path):
    out = defaultdict(list)
    for r in map(json.loads, open(path)):
        out[r["id"]].append(r)
    return out


def units(text):
    return [c for c in text if c.isalnum()] if any("\u3040" <= c <= "\u9fff" for c in text) else text.lower().split()


def repeated(rows, n=6):
    seen, total, again = set(), 0, 0
    for r in rows:
        u = units(r["text"])
        for i in range(len(u) - n + 1):
            key = tuple(u[i : i + n])
            total += 1
            again += key in seen
            seen.add(key)
    return again / total if total else 0.0


a, b = load(sys.argv[1]), load(sys.argv[2])
for k in a:
    for name, rows in (("base", a[k]), ("cand", b[k])):
        waits = [y["at"] - x["at"] for x, y in zip(rows, rows[1:])]
        size = sum(len("".join(units(r["text"]))) for r in rows)
        sure = sum(not r["held"] and (r["conf"] or 0) >= -0.25 for r in rows)
        print(f"{k} {name} lines {len(rows):3d} letters {size:5d} longest wait {max(waits or [0]):5.1f} s  repeated {repeated(rows):.1%}  sure {sure} silent {sum(r['held'] for r in rows)}  {dict(Counter(r['lang'] for r in rows).most_common(5))}")
if "--show" in sys.argv:
    for k in a:
        for name, rows in (("BASE", a[k]), ("CAND", b[k])):
            print(k, name, " ‖ ".join(r["text"] for r in rows)[:900])

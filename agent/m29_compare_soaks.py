"""Compare two m25_soak.py runs line by line: wrong-direction pieces, words, delay, lines without a translation."""
import json, statistics as st, sys
from collections import defaultdict
from pathlib import Path

seconds = lambda clock: sum(float(x) * 60**i for i, x in enumerate(reversed(clock.split(":"))))


def load(folder):
    finals = [m for m in map(json.loads, open(Path(folder) / "messages.jsonl")) if m["type"] == "final"]
    lines = defaultdict(list)
    for m in finals:
        lines[m["segmentId"]].append(m)
    rows = []
    for number, parts in sorted(lines.items()):
        done = [m for m in parts if m["original"].strip()]
        if not done:
            rows.append(dict(number=number, original="", wrong=[m["translation"] for m in parts], right="", needs=False))
            continue
        last = done[-1]
        wrong = [m["translation"] for m in parts if m["targetLang"] == last["language"] and m["translation"].strip() and last["language"] != last["targetLang"]]
        right = " ".join(m["translation"] for m in parts if m["targetLang"] == last["targetLang"]).strip()
        rows.append(dict(number=number, original=last["original"], wrong=wrong, right=right, needs=last["language"] != last["targetLang"]))
    lag = lambda some: sorted(m["at"] - seconds(m["end"]) for m in some)
    return rows, lag([m for m in finals if m["original"].strip()]), lag([m for m in finals if not m["original"].strip()])


runs = [load(folder) for folder in sys.argv[1:3]]
for name, (rows, full, early) in zip(sys.argv[1:3], runs):
    print(Path(name).name, "lines", len(rows), "wrong direction", sum(bool(r["wrong"]) for r in rows),
          "untranslated", sum(r["needs"] and not r["right"] for r in rows))
    for kind, v in (("finished", full), ("early", early)):
        print(f"   {kind}: n={len(v)} median {st.median(v):.2f} p90 {v[int(.9 * len(v))]:.2f} max {v[-1]:.2f} s")
a, b = (rows for rows, _, _ in runs)
print("same recognized lines:", [r["original"] for r in a] == [r["original"] for r in b])
for r in b:
    if r["wrong"] or (r["needs"] and not r["right"]):
        print("STILL", r)
before = {r["number"]: r for r in b}
for r in [r for r in a if r["wrong"]][:8]:
    n = before.get(r["number"])
    print("LINE", r["original"][:90], "\n   before", r["wrong"], "|", r["right"][:90], "\n   after ", n and n["wrong"], "|", n and n["right"][:90])

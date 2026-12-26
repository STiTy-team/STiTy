"""Wrong-direction early pieces and first-piece delay of m29 replays. usage: m29_score.py REC.jsonl BASE.jsonl [RULE.jsonl ...] [-v]"""
import json, statistics as st, sys

HOME, PEER = "ko", "en"
verbose = "-v" in sys.argv
rec, *runs = [a for a in sys.argv[1:] if a != "-v"]
direction = lambda lang: PEER if lang in ("", HOME) else HOME
lines, n, start = {}, 1, None
for raw in open(rec):
    d = json.loads(raw)
    if d["kind"] == "Partial":
        if d["text"] and start is None: start = d["at"]
        continue
    lines[n] = dict(text=d["original"], lang=d["language"], to=direction(d["language"]), start=start if start is not None else d["at"], end=d["at"])
    n, start = n + 1, None
pct = lambda v, q: sorted(v)[int(q * (len(v) - 1))]


def read(path):
    wrong, right, first = {}, {}, {}
    for raw in open(path):
        p = json.loads(raw)
        if not p["translation"].strip() or p["line"] not in lines: continue
        good = p["target"] == lines[p["line"]]["to"]
        if not p["final"]: (right if good else wrong).setdefault(p["line"], []).append(p)
        if good: first.setdefault(p["line"], p["at"])
    return wrong, right, first


base = None
for path in runs:
    wrong, right, first = read(path)
    print(f"{path.rsplit('/', 1)[-1]}: lines {len(lines)} | wrong-direction lines {len(wrong)}, pieces {sum(map(len, wrong.values()))} | right early pieces {sum(map(len, right.values()))} on {len(right)} lines | lines with a right translation {len(first)}", end="")
    delays = [first[k] - lines[k]["start"] for k in first]
    print(f" | first right piece after line start: median {st.median(delays):.2f} p90 {pct(delays, .9):.2f}")
    if base is None: base = wrong, right, first
    else:
        change = [first[k] - base[2][k] for k in first if k in base[2]]
        early = [k for k in base[1] if k not in right]
        print(f"   fixed {len(set(base[0]) - set(wrong))}, new wrong {sorted(set(wrong) - set(base[0]))} | lines that lost every right early piece {len(early)} {early}, gained {len(set(right) - set(base[1]))} | lines that lost all translation {sorted(set(base[2]) - set(first))}")
        print(f"   change of first right piece: n={len(change)} median {st.median(change):+.2f} p90 {pct(change, .9):+.2f} max {max(change):+.2f} min {min(change):+.2f} | later by >0.1 s: {sum(c > .1 for c in change)}, earlier by >0.1 s: {sum(c < -.1 for c in change)}")
    if verbose:
        for k, ps in sorted(wrong.items()):
            print(f"   {k} [{lines[k]['lang']}] {lines[k]['text'][:90]}")
            for p in ps: print(f"        {p['at']} {p['language']}>{p['target']} {p['reason']} | {p['draft_of'][:90]} | {p['translation'][:90]}")

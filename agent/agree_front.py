"""Does a second decode (denoised-mix or levelled audio) tell right lines from wrong ones better than the score alone? Uses finished lab output.
usage: python agent/agree_front.py"""
import json
import re
import sys

norm = lambda s: re.sub(r"[\W_]", "", s.lower())


def cer(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1] / max(1, len(a), len(b))


T = {t["id"]: t for t in map(json.loads, open("../datasets/northstar-chaos/manifest.jsonl"))}
rows = []
for r in map(json.loads, open("agent/asrlab/front.jsonl")):
    if r["context"] != 0:
        continue
    text, conf = r["out"]["raw"][:2]
    if not norm(text) or conf is None:
        continue
    row = {"wrong": cer(norm(text), norm(T[r["id"]]["reference"]["transcript"])), "conf": conf, "text": text, "ref": T[r["id"]]["reference"]["transcript"], "id": r["id"]}
    for v in ("mix50", "lev", "mix75", "wetg", "wet8"):
        row[v] = 1 - cer(norm(text), norm(r["out"][v][0]))
    rows.append(row)
good, bad = [r for r in rows if r["wrong"] <= .3], [r for r in rows if r["wrong"] >= .6]
print("turns", len(rows), "right", len(good), "wrong", len(bad))
auc = lambda f: sum((f(a) > f(b)) + .5 * (f(a) == f(b)) for a in good for b in bad) / len(good) / len(bad)
print("score alone", round(auc(lambda r: r["conf"]), 3))
for v in ("mix50", "lev", "mix75", "wetg", "wet8"):
    print(v, "agreement", round(auc(lambda r: r[v]), 3), "score + agreement", round(auc(lambda r: r["conf"] + .5 * r[v]), 3))
for keep in (.99, .97, .95):
    for name, f in (("score", lambda r: r["conf"]), ("score+mix75", lambda r: r["conf"] + .5 * r["mix75"]), ("score+wetg", lambda r: r["conf"] + .5 * r["wetg"])):
        cut = sorted(map(f, good))[int(len(good) * (1 - keep))]
        print(f"keep {keep:.0%} of right lines, {name}: wrong lines let through {sum(f(b) >= cut for b in bad)}/{len(bad)}")

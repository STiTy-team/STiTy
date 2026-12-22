"""What a confidence gate would silence. usage: python agent/gate_report.py agent/asrlab/race.jsonl"""
import json
import re
import sys
from difflib import SequenceMatcher

rows = [json.loads(l) for l in open(sys.argv[1])]
norm = lambda s: re.sub(r"[\W_]", "", s.lower())


def ed(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1):
            q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]


for r in rows:
    k = max(r["lid"], key=r["lid"].get)
    v = r["race"][k]
    r["pick"], r["hyp"] = k, v["text"]
    r["score"] = v["logprob"] / max(1, v["tokens"])
    others = [norm(o["text"]) for l, o in r["race"].items() if l != k]
    r["agree"] = sum(SequenceMatcher(None, norm(v["text"]), o).ratio() for o in others) / len(others)
    r["lidp"] = r["lid"][k]
    r["cer"] = min(1, ed(norm(r["ref"]), norm(v["text"])) / max(1, len(norm(r["ref"]))))
sets = {"calm": [r for r in rows if not r["scene"]], "chaos": [r for r in rows if r["scene"]]}
for n, s in sets.items():
    print(n, len(s), "turns; unusable (CER>0.6):", sum(r["cer"] > .6 for r in s))


def auc(part, key):
    bad, good = [r[key] for r in part if r["cer"] > .6], [r[key] for r in part if r["cer"] <= .3]
    return sum((b < g) + .5 * (b == g) for b in bad for g in good) / (len(bad) * len(good))


print("chaos, chance a bad turn ranks below a good one:", {k: round(auc(sets["chaos"], k), 3) for k in ("score", "agree", "lidp")})
for key, cuts in (("score", (-.2, -.3, -.4, -.5, -.6)), ("agree", (.3, .4, .5, .6, .7))):
    for c in cuts:
        out = []
        for n, s in sets.items():
            cut = [r for r in s if r[key] < c]
            out.append(f"{n}: silences {sum(r['cer'] > .6 for r in cut)} unusable, {sum(.3 < r['cer'] <= .6 for r in cut)} poor, {sum(r['cer'] <= .3 for r in cut)} good")
        print(f"{key} < {c}  " + " | ".join(out))
print("\ncalm turns silenced at score < -0.3")
for r in sets["calm"]:
    if r["score"] < -.3:
        print(f"  {r['score']:.2f} agree {r['agree']:.2f} cer {r['cer']:.2f} | {r['ref'][:60]} | {r['hyp'][:60]}")

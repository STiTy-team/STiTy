"""Which way of choosing the language gives the best transcript? usage: python agent/race_report.py agent/asrlab/race.jsonl [--show N]"""
import json
import re
import sys
from collections import Counter, defaultdict

rows = [json.loads(l) for l in open(sys.argv[1])]
show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 0
norm = lambda s: re.sub(r"[\W_]", "", s.lower())


def ed(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1):
            q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]


best = lambda d: max(d, key=d.get)
avg = lambda r: {k: v["logprob"] / max(1, v["tokens"]) for k, v in r["race"].items()}
total = lambda r: {k: v["logprob"] for k, v in r["race"].items()}
mix = lambda r, w: {k: r["lid"][k] + w * total(r)[k] for k in r["lid"]}
seven = {"ko", "en", "ja", "zh", "es", "fr", "vi"}
PICK = {
    "told ko+en only (today)": lambda r: best({k: r["lid"][k] for k in ("ko", "en")}),
    "detector, 14 open": lambda r: best(r["lid"]),
    "race: mean token score": lambda r: best(avg(r)),
    "race: total score": lambda r: best(total(r)),
    "detector + 0.3 race": lambda r: best(mix(r, 0.3)),
    "detector + 1.0 race": lambda r: best(mix(r, 1.0)),
    "detector on first 1 s": lambda r: best(r["early"].get("1.0", r["lid"])),
    "detector on first 2 s": lambda r: best(r["early"].get("2.0", r["lid"])),
    "true language (ceiling)": lambda r: r["lang"],
}
groups = {"calm host": lambda r: not r["scene"] and "host" in r["tags"], "calm guest": lambda r: not r["scene"] and "guest" in r["tags"],
          "chaos host": lambda r: r["scene"] and "host" in r["tags"], "chaos guest": lambda r: r["scene"] and "guest" in r["tags"]}
print(f"{'':26s}" + "".join(f"{g:>22s}" for g in groups) + "\n" + f"{'':26s}" + "      lang ok   CER   " * 4)
for name, pick in PICK.items():
    line = f"{name:26s}"
    for cond in groups.values():
        part = [r for r in rows if cond(r)]
        ok = sum(pick(r) == r["lang"] for r in part) / len(part)
        e = sum(min(ed(norm(r["ref"]), norm(r["race"][pick(r)]["text"])), len(norm(r["ref"]))) for r in part)
        line += f"{ok:12.0%}{e / sum(len(norm(r['ref'])) for r in part):8.3f}  "
    print(line)
wrong = [r for r in rows if best(r["lid"]) != r["lang"]]
print("detector mistakes", Counter((r["lang"], best(r["lid"])) for r in wrong).most_common(12))
for r in wrong[:show]:
    k, a = best(r["lid"]), avg(r)
    print(f"\n{r['id']} {r['tags']} {r['scene']} {r['duration']}s\n  REF {r['ref'][:110]}\n  detector {k} p={2.718 ** r['lid'][k]:.2f} score {a[k]:.2f}: {r['race'][k]['text'][:110]}"
          f"\n  true {r['lang']} p={2.718 ** r['lid'][r['lang']]:.2f} score {a[r['lang']]:.2f}: {r['race'][r['lang']]['text'][:110]}")

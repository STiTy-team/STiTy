"""Print items whose commits differ between two runs: original, language, translation."""
import json
import sys
from pathlib import Path


def commits(run):
    out = {}
    for l in (Path(run) / "items.jsonl").read_text().splitlines():
        r = json.loads(l)
        out[r["id"]] = (r.get("src_lang"), [(x["original"], x.get("language"), x.get("translation"), x.get("commit_reason"))
                                            for x in r["records"] if x["type"] == "translated"])
    return out


a, b = commits(sys.argv[1]), commits(sys.argv[2])
n = 0
for k in a:
    if a[k][1] != b.get(k, (None, None))[1]:
        n += 1
        print(f"== {k} ({a[k][0]})")
        for tag, side in (("base", a[k][1]), ("cand", b[k][1])):
            for o, lang, t, why in side:
                print(f"  {tag} [{lang}|{why}] {o}  ->  {t}")
print(n, "items differ")

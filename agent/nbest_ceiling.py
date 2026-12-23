"""Best possible gain from re-ranking the recognizer's alternatives (dev lines decoded alone). usage: python agent/nbest_ceiling.py"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
held_out = json.dumps(json.load(open(ROOT / "agent/splits_northstar.json")).get("test_ids", []))


def norm(s):
    return re.sub(r"[^\w\s]", "", s.lower())


def dist(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1):
            c.append(min(p[j] + 1, c[-1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]


refs = {}
for name in ("northstar-260928", "northstar-v3"):
    for f in (ROOT.parent / "datasets" / name).glob("*.jsonl"):
        for line in open(f):
            d = json.loads(line)
            r = d.get("reference")
            text = r.get("transcript") if isinstance(r, dict) else None
            if d.get("id") and text:
                refs.setdefault(d["id"], text)
for f in ("ns", "v3"):
    rows = [json.loads(line) for line in open(ROOT / f"agent/asrlab/{f}.jsonl")]
    rows = [r for r in rows if f'"{r["id"]}"' not in held_out]
    print(f, "lines", len(rows), "with reference", sum(r["id"] in refs for r in rows))
    for lang in ("ko", "en"):
        n = one = best = 0
        fixed = []
        for r in rows:
            if r["lang"] != lang or r["id"] not in refs or not r["nbest"]:
                continue
            split = (lambda s: list(norm(s).replace(" ", ""))) if lang == "ko" else (lambda s: norm(s).split())
            ref = split(refs[r["id"]])
            errors = [dist(split(x), ref) for x in r["nbest"]]
            n, one, best = n + len(ref), one + errors[0], best + min(errors)
            if min(errors) < errors[0]:
                fixed.append((errors[0] - min(errors), refs[r["id"]], r["nbest"][0], r["nbest"][errors.index(min(errors))]))
        if n:
            print(f"  {lang} ({'letters' if lang == 'ko' else 'words'}) errors: first {one / n:.4f}, best of list {best / n:.4f}, improvable lines {len(fixed)}")
        if lang == "ko":
            for gain, ref, a, b in sorted(fixed, reverse=True)[:8]:
                print(f"    {gain}\n      REF {ref[:130]}\n      1st {a[:130]}\n      alt {b[:130]}")
    for r in rows:
        if re.search("2차|아재|안 지세요", refs.get(r["id"], "")):
            print("  SOUND-ALIKE", r["id"], refs[r["id"]][:70], "|", [x[:70] for x in r["nbest"]])

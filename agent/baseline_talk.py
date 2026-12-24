"""Ours against the shipped pipelines, from the sentences saved by agent/shipped_score.sh r2.
Example text comes from dev scenes 1, 2, 5, 6 only. usage: python3 -I agent/baseline_talk.py [BASE] """
import json
import random
import sys
from statistics import mean

D = "agent/logs/rescore_r2/"
sentences, scores, table = (json.load(open(D + f)) for f in ("sentences.json", "scores.json", "table.json"))
NAMES = ["shipped-en", "vela-en", "ours-en", "shipped-ko", "vela-ko", "cutboth-ko", "finish-ko", "ours-ko"]
runs, at = {}, 0
for name in NAMES:
    n = table[f"{name[-2:]} | all six | {name}"]["sentences"]
    runs[name] = [dict(s, comet=c) for s, c in zip(sentences[at : at + n], scores[at : at + n], strict=True)]
    at += n
assert at == len(sentences)
for name in NAMES:
    assert abs(mean(s["comet"] for s in runs[name]) - table[f"{name[-2:]} | all six | {name}"]["comet"]) < 1e-6, name
order_en = {(s["src"], s["ref"]): i for i, s in enumerate(runs["ours-en"])}
dev_n = {l: table[f"{l} | dev 1,2,5,6 | ours-{l}"]["sentences"] for l in ("en", "ko")}
dev_keys = {"en": {(s["src"], s["ref"]) for s in runs["ours-en"][: dev_n["en"]]}}
rng = random.Random(0)
for base in NAMES:
    lang = base[-2:]
    if base.startswith("ours"):
        continue
    ours = {(s["src"], s["ref"]): s for s in runs["ours-" + lang]}
    pairs = [(b, ours[b["src"], b["ref"]]) for b in runs[base]]
    d = [o["comet"] - b["comet"] for b, o in pairs]
    boot = sorted(mean(rng.choices(d, k=len(d))) for _ in range(5000))
    low = lambda i: sum(p[i]["comet"] < 0.5 for p in pairs)  # noqa: E731
    print(f"{base}: {mean(d):+.3f} [{boot[125]:+.3f}, {boot[4874]:+.3f}] n={len(d)} | ours better by .05+: {sum(x > .05 for x in d)}, worse: {sum(x < -.05 for x in d)}, close: {sum(abs(x) <= .05 for x in d)} | below .5: theirs {low(0)}, ours {low(1)}")
if len(sys.argv) > 1:
    base = sys.argv[1]
    lang = base[-2:]
    ours = {(s["src"], s["ref"]): s for s in runs["ours-" + lang]}
    if lang == "en":
        picked = [b for b in runs[base] if (b["src"], b["ref"]) in dev_keys["en"]]
        assert len(picked) == dev_n["en"]
    else:
        items = [json.loads(l) for l in open(sys.argv[2])]
        text = " ".join(json.dumps(r["reference"], ensure_ascii=False) for r in items if r["id"] in ("scene1", "scene2", "scene5", "scene6"))
        held = " ".join(json.dumps(r["reference"], ensure_ascii=False) for r in items if r["id"] in ("scene3", "scene4"))
        picked = [b for b in runs[base] if b["src"] in text and b["src"] not in held]
        print("dev sentences located", len(picked), "of", dev_n["ko"])
    for b in sorted(picked, key=lambda b: b["comet"] - ours[b["src"], b["ref"]]["comet"]):
        o = ours[b["src"], b["ref"]]
        print(f"{o['comet'] - b['comet']:+.2f}\n  SAID {b['src']}\n  REF  {b['ref']}\n  THEM {b['comet']:.2f} {b['mt']}\n  OURS {o['comet']:.2f} {o['mt']}")
